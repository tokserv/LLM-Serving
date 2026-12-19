"""Self-check: batched engines pick the same tokens as a single-request forward pass."""
import asyncio, threading, time
import torch
from server import MODEL, ModelManager, WorkloadManager, LLMEngine, Sequence
from loadtest import PROMPTS

N_TOK = [24, 40, 8, 32, 16, 40]


async def main():
    mm = ModelManager(MODEL)
    refs = []
    for p, n in zip(PROMPTS, N_TOK):
        ids = mm.tok(p, return_tensors="pt").input_ids.cuda()
        out = mm.model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
        refs.append(mm.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    from paged import PagedEngine
    for stage, (mb, every, stream) in {2: (8, False, False), 4: (8, True, True), 5: (8, True, True)}.items():
        wm = WorkloadManager(mb, every, 0)
        # tiny pool forces stage 5 to wait for and reuse freed blocks
        eng = PagedEngine(mm, wm, stream, num_blocks=12) if stage == 5 else LLMEngine(mm, wm, stream)
        threading.Thread(target=eng.run, daemon=True).start()
        loop, seqs = asyncio.get_running_loop(), []
        for i, (p, n) in enumerate(zip(PROMPTS, N_TOK)):
            s = Sequence(mm.tok(p)["input_ids"], n, True, asyncio.Queue(), loop)
            wm.add(s); seqs.append(s)
            await asyncio.sleep(0.15 * (i % 3))  # staggered arrivals -> mid-batch joins
        outs = []
        for s in seqs:
            parts = []
            while (x := await s.out.get()) is not None:
                parts.append(x)
            outs.append("".join(parts))
        same = sum(o == r for o, r in zip(outs, refs))
        # bf16 batching can flip near-ties, so allow each token to be within TOL of the argmax
        TOL = 0.5
        worst = 0.0
        for s in seqs:
            ids = torch.tensor([s.prompt_ids + s.generated], device="cuda")
            with torch.inference_mode():
                lg = mm.model(ids).logits[0, len(s.prompt_ids) - 1:-1].float()
                gap = lg.max(-1).values - lg.gather(1, torch.tensor(s.generated, device="cuda")[:, None])[:, 0]
            worst = max(worst, gap.max().item())
        print(f"stage {stage}: {same}/{len(refs)} exact vs generate(), worst gap to argmax {worst:.3f} (tol {TOL})")
        for o, r in zip(outs, refs):
            if o != r:
                k = next((j for j, (a, b) in enumerate(zip(o, r)) if a != b), min(len(o), len(r)))
                print(f"  diverge at char {k}/{len(r)}:", repr(r[k-20:k+30]), "vs", repr(o[k-20:k+30]))
        assert worst <= TOL, f"stage {stage}: engine token {worst:.2f} logits below argmax"
    print("OK")


asyncio.run(main())
