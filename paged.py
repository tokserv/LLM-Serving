"""Stage 5: continuous batching with a paged KV cache.

KV lives in a pool of fixed 16-token blocks allocated once. Each request holds
a list of block ids and returns them when it ends, so joins and leaves copy
nothing. Weights are the Hugging Face Qwen3 modules; the forward pass is
rewritten so attention reads K/V through each request's blocks.
"""
import torch
import torch.nn.functional as F

BLOCK = 16


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class PagedEngine:
    """Stage 4's loop, with KV in fixed blocks instead of one padded tensor."""

    def __init__(self, mm, wm, stream, reserve_gb=0.8, max_prefill_tokens=4096, num_blocks=None):
        from server import LLMEngine
        base = LLMEngine(mm, wm, stream)
        self.add_token, self.is_done, self.finish = base.add_token, base.is_done, base.finish
        self.tok, self.model, self.wm = mm.tok, mm.model, wm
        cfg = self.model.config
        self.L, self.nh, self.nkv = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.max_prefill_tokens = max_prefill_tokens
        bytes_per_block = 2 * self.L * BLOCK * self.nkv * self.hd * 2  # K+V, all layers, bf16
        if num_blocks is None:  # all free memory except working space for activations
            free, _ = torch.cuda.mem_get_info()
            num_blocks = int((free - reserve_gb * 2**30) // bytes_per_block)
        self.num_blocks = num_blocks
        shape = (num_blocks, BLOCK, self.nkv, self.hd)
        self.kc = [torch.empty(shape, dtype=torch.bfloat16, device="cuda") for _ in range(self.L)]
        self.vc = [torch.empty(shape, dtype=torch.bfloat16, device="cuda") for _ in range(self.L)]
        self.free = list(range(num_blocks - 1, -1, -1))
        print(f"[paged] {num_blocks} blocks x {BLOCK} tokens = {num_blocks * BLOCK} KV tokens "
              f"({num_blocks * bytes_per_block / 2**30:.2f} GiB)", flush=True)
        self.stats = {"steps": 0, "alloc_tok_sum": 0, "used_tok_sum": 0, "peak_running": 0,
                      "preempted": 0, "joins": 0}

    @staticmethod
    def length(s):
        return len(s.prompt_ids) + len(s.generated)

    def release(self, s):
        self.free.extend(s.blocks)
        s.blocks = []

    def grow(self, s, n_tokens):
        """Give s enough blocks for n_tokens; False if the pool is empty."""
        need = -(-n_tokens // BLOCK) - len(s.blocks)
        if need > len(self.free):
            return False
        s.blocks += [self.free.pop() for _ in range(need)]
        return True

    @torch.inference_mode()
    def forward(self, seqs, q_lens, ctx_lens):
        """Run the last q_lens[i] tokens of each seq; return logits of each seq's last token."""
        ids, pos, slots = [], [], []
        for s, q, c in zip(seqs, q_lens, ctx_lens):
            ids += (s.prompt_ids + s.generated)[c - q:c]
            for p in range(c - q, c):
                pos.append(p)
                slots.append(s.blocks[p // BLOCK] * BLOCK + p % BLOCK)
        ids, pos, slots = (torch.tensor(x, device="cuda") for x in (ids, pos, slots))

        m = self.model.model
        h = m.embed_tokens(ids)
        cos, sin = m.rotary_emb(h[None], pos[None])
        cos, sin = cos[0][:, None], sin[0][:, None]
        T = h.shape[0]
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(T, self.nh, self.hd))
            k = a.k_norm(a.k_proj(x).view(T, self.nkv, self.hd))
            v = a.v_proj(x).view(T, self.nkv, self.hd)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            self.kc[i].view(-1, self.nkv, self.hd)[slots] = k
            self.vc[i].view(-1, self.nkv, self.hd)[slots] = v
            o = self.attend(i, q, seqs, q_lens, ctx_lens)
            h = h + a.o_proj(o.reshape(T, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        last = torch.tensor(q_lens, device="cuda").cumsum(0) - 1
        return self.model.lm_head(m.norm(h[last])).float()

    def attend(self, i, q, seqs, q_lens, ctx_lens):
        """Gather each seq's blocks into contiguous K/V, then causal SDPA."""
        # shortcut: one SDPA call per sequence; a fused paged-attention kernel would be faster
        out, start = [], 0
        for s, ql, cl in zip(seqs, q_lens, ctx_lens):
            blocks = torch.tensor(s.blocks[:-(-cl // BLOCK)], device="cuda")
            K = self.kc[i][blocks].reshape(-1, self.nkv, self.hd)[:cl].transpose(0, 1)
            V = self.vc[i][blocks].reshape(-1, self.nkv, self.hd)[:cl].transpose(0, 1)
            Q = q[start:start + ql].transpose(0, 1)
            mask = torch.ones(ql, cl, dtype=torch.bool, device=q.device).tril(cl - ql)
            out.append(F.scaled_dot_product_attention(Q, K, V, attn_mask=mask, enable_gqa=True).transpose(0, 1))
            start += ql
        return torch.cat(out)

    @torch.inference_mode()
    def run(self):
        """Admit what fits, drop finished requests, decode one token for all; repeat."""
        running = []
        while True:
            new = self.wm.admit(running)
            take, budget, back = [], self.max_prefill_tokens, []
            for s in new:
                if not hasattr(s, "blocks"):
                    s.blocks = []
                n = self.length(s)
                if n <= budget and self.grow(s, n):
                    take.append(s)
                    budget -= n
                else:
                    back.append(s)
            if back:
                self.wm.requeue_front(back)
            if take:
                lens = [self.length(s) for s in take]
                logits = self.forward(take, lens, lens)
                for s, t in zip(take, logits.argmax(-1).tolist()):
                    self.add_token(s, t)
                running += take
                self.stats["joins"] += len(take)

            still = []
            for s in running:
                if self.is_done(s):
                    self.finish(s)
                    self.release(s)
                else:
                    still.append(s)
            running = still
            if not running:
                continue

            # pool dry: preempt the newest request; it is recomputed when readmitted
            while any(not self.grow(s, self.length(s)) for s in running):
                victim = running.pop()
                self.release(victim)
                self.stats["preempted"] += 1
                self.wm.requeue_front([victim])
            if not running:
                continue

            ctx = [self.length(s) for s in running]
            logits = self.forward(running, [1] * len(running), ctx)
            for s, t in zip(running, logits.argmax(-1).tolist()):
                self.add_token(s, t)
            st = self.stats
            st["steps"] += 1
            st["alloc_tok_sum"] += sum(len(s.blocks) for s in running) * BLOCK
            st["used_tok_sum"] += sum(ctx)
            st["peak_running"] = max(st["peak_running"], len(running))
