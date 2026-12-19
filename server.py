"""LLM inference server from scratch, in 5 stages.

  --stage 1  one request at a time
  --stage 2  static batching
  --stage 3  static batching + streaming
  --stage 4  continuous batching + streaming
  --stage 5  stage 4 + paged KV cache (paged.py)

Serves an OpenAI-style /v1/completions endpoint.
shortcut: the engine runs in a thread, not its own process; upgrade for multi-GPU.
"""
import argparse, asyncio, json, threading, time, uuid
from dataclasses import dataclass, field

import torch
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import uvicorn

MODEL = "Qwen/Qwen3-1.7B"


class ModelManager:
    """Loads the model onto the GPU once."""
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()


@dataclass
class Sequence:
    """One request and its generated tokens."""
    prompt_ids: list
    max_tokens: int
    ignore_eos: bool
    out: asyncio.Queue
    loop: asyncio.AbstractEventLoop
    skip_special: bool = True
    generated: list = field(default_factory=list)
    sent_text: str = ""

    def emit(self, item):
        """Send text to the client; None ends the answer."""
        self.loop.call_soon_threadsafe(self.out.put_nowait, item)


class WorkloadManager:
    """Request queue and admission policy."""
    def __init__(self, max_batch, admit_every_step, batch_wait_s):
        self.q, self.cv = [], threading.Condition()
        self.max_batch, self.every_step, self.batch_wait_s = max_batch, admit_every_step, batch_wait_s

    def add(self, seq):
        with self.cv:
            self.q.append(seq)
            self.cv.notify()

    def admit(self, running):
        """Return the requests that may join the batch now."""
        with self.cv:
            if running and not self.every_step:
                return []  # static batching
            if not running:
                while not self.q:
                    self.cv.wait()
                if self.batch_wait_s:  # short window so a burst lands in one batch
                    self.cv.wait_for(lambda: len(self.q) >= self.max_batch, self.batch_wait_s)
            n = self.max_batch - len(running)
            new, self.q = self.q[:n], self.q[n:]
            return new

    def requeue_front(self, seqs):
        """Put requests back at the front of the queue."""
        with self.cv:
            self.q[:0] = seqs


class LLMEngine:
    """Generation loop over one left-padded KV cache."""
    def __init__(self, mm, wm, stream):
        self.tok, self.model, self.wm, self.stream = mm.tok, mm.model, wm, stream
        self.eos = self.tok.eos_token_id
        self.stats = {"steps": 0, "alloc_tok_sum": 0, "used_tok_sum": 0, "peak_running": 0, "joins": 0}

    @torch.inference_mode()
    def prefill(self, seqs):
        """Run new prompts; return KV cache, mask and first token."""
        L = max(len(s.prompt_ids) for s in seqs)
        ids = torch.full((len(seqs), L), self.tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s.prompt_ids):] = torch.tensor(s.prompt_ids)
            mask[i, L - len(s.prompt_ids):] = 1
        ids, mask = ids.cuda(), mask.cuda()
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                         past_key_values=DynamicCache(), use_cache=True)
        kv = [(l.keys, l.values) for l in out.past_key_values.layers]
        return kv, mask, out.logits[:, -1].argmax(-1)

    @staticmethod
    def merge_batches(kv_a, m_a, kv_b, m_b):
        """Stack two batches, left-padding the shorter one."""
        T = max(m_a.shape[1], m_b.shape[1])
        def left_pad(x, T):  # sequence dim is -2 for KV, -1 for the mask
            d = -2 if x.dim() == 4 else -1
            pad = T - x.shape[d]
            if pad == 0:
                return x
            shape = list(x.shape); shape[d] = pad
            return torch.cat([x.new_zeros(shape), x], dim=d)
        kv = [(torch.cat([left_pad(ka, T), left_pad(kb, T)]), torch.cat([left_pad(va, T), left_pad(vb, T)]))
              for (ka, va), (kb, vb) in zip(kv_a, kv_b)]
        return kv, torch.cat([left_pad(m_a, T), left_pad(m_b, T)])

    def add_token(self, s, tid):
        """Record a token and stream any new text."""
        s.generated.append(tid)
        if self.stream:
            text = self.tok.decode(s.generated, skip_special_tokens=s.skip_special)
            if not text.endswith("�") and len(text) > len(s.sent_text):
                s.emit(text[len(s.sent_text):]); s.sent_text = text

    def is_done(self, s):
        return len(s.generated) >= s.max_tokens or (not s.ignore_eos and s.generated[-1] == self.eos)

    def finish(self, s):
        """Send the remaining text and end the answer."""
        text = self.tok.decode(s.generated, skip_special_tokens=s.skip_special)
        if len(text) > len(s.sent_text):
            s.emit(text[len(s.sent_text):])
        s.emit(None)

    @torch.inference_mode()
    def run(self):
        """Admit, drop finished, decode one token; repeat."""
        running, kv, mask, last = [], None, None, None
        while True:
            new = self.wm.admit(running)
            if new:
                nkv, nmask, nlast = self.prefill(new)
                for s, t in zip(new, nlast.tolist()):
                    self.add_token(s, t)
                if running:
                    kv, mask = self.merge_batches(kv, mask, nkv, nmask)
                    last = torch.cat([last, nlast])
                else:
                    kv, mask, last = nkv, nmask, nlast
                running += new
                self.stats["joins"] += len(new)
            keep = [i for i, s in enumerate(running) if not self.is_done(s)]
            for i, s in enumerate(running):
                if i not in keep:
                    self.finish(s)
            if len(keep) < len(running):
                if not keep:
                    running = []; continue
                idx = torch.tensor(keep, device="cuda")
                kv = [(k[idx], v[idx]) for k, v in kv]
                mask, last = mask[idx], last[idx]
                running = [running[i] for i in keep]
                cut = int((mask.sum(0) == 0).sum())  # all-padding columns on the left
                if cut and (mask[:, :cut] == 0).all():
                    kv = [(k[:, :, cut:], v[:, :, cut:]) for k, v in kv]; mask = mask[:, cut:]
            pos = mask.sum(-1, keepdim=True)
            mask = torch.cat([mask, mask.new_ones((len(running), 1))], -1)
            st = self.stats  # KV slots held (with padding) vs real tokens
            st["steps"] += 1; st["alloc_tok_sum"] += mask.numel()
            st["used_tok_sum"] += sum(len(s.prompt_ids) + len(s.generated) for s in running)
            st["peak_running"] = max(st["peak_running"], len(running))
            out = self.model(input_ids=last[:, None], attention_mask=mask, position_ids=pos,
                             past_key_values=DynamicCache(kv), use_cache=True)
            kv = [(l.keys, l.values) for l in out.past_key_values.layers]
            last = out.logits[:, -1].argmax(-1)
            for s, t in zip(running, last.tolist()):
                self.add_token(s, t)


def build_app(stage, max_batch):
    # stage -> (max batch, admit every step, batch wait s, stream)
    cfg = {1: (1, False, 0, False), 2: (max_batch, False, 0.05, False),
           3: (max_batch, False, 0.05, True), 4: (max_batch, True, 0, True),
           5: (max_batch, True, 0, True)}[stage]
    mb, every, wait, stream = cfg
    mm = ModelManager(MODEL)
    wm = WorkloadManager(mb, every, wait)
    if stage == 5:
        from paged import PagedEngine
        engine = PagedEngine(mm, wm, stream)
    else:
        engine = LLMEngine(mm, wm, stream)
    threading.Thread(target=engine.run, daemon=True).start()
    app = FastAPI()

    @app.post("/v1/completions")
    async def completions(req: Request):
        body = await req.json()
        seq = Sequence(mm.tok(body["prompt"])["input_ids"], int(body.get("max_tokens", 128)),
                       bool(body.get("ignore_eos", False)), asyncio.Queue(), asyncio.get_running_loop(),
                       bool(body.get("skip_special_tokens", True)))
        wm.add(seq)
        rid = f"cmpl-{uuid.uuid4().hex[:8]}"

        async def sse():
            while (piece := await seq.out.get()) is not None:
                yield f"data: {json.dumps({'id': rid, 'choices': [{'index': 0, 'text': piece}]})}\n\n"
            yield "data: [DONE]\n\n"

        if body.get("stream"):
            return StreamingResponse(sse(), media_type="text/event-stream")
        parts = []
        while (piece := await seq.out.get()) is not None:
            parts.append(piece)
        return {"id": rid, "choices": [{"index": 0, "text": "".join(parts)}],
                "usage": {"completion_tokens": len(seq.generated)}}

    @app.get("/health")
    def health():
        return {"stage": stage, "max_batch": mb}

    @app.get("/stats")
    def stats():
        """Peak GPU memory and KV usage."""
        return {"peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                **getattr(engine, "stats", {})}

    @app.post("/reset_stats")
    def reset_stats():
        torch.cuda.reset_peak_memory_stats()
        return {}

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5], required=True)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(build_app(a.stage, a.max_batch), host="127.0.0.1", port=a.port, log_level="warning")
