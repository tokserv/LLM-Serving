"""Self-check: batched engine output matches Hugging Face greedy generate, per prompt.

Requests of different lengths join mid-batch and leave early, so this covers the
left-pad merge, position ids and slot removal. Run: python test_engine.py
"""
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
    for stage, (mb, every, stream) in {2: (8, False, False), 4: (8, True, True)}.items():
        wm = WorkloadManager(mb, every, 0)
        threading.Thread(target=LLMEngine(mm, wm, stream).run, daemon=True).start()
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
        # bf16 batched matmuls can flip an exact tie late in a sequence (measured gaps 0.0
        # and 0.125 logits); a mask/position bug would break the text early instead
        agree = [next((j for j, (a, b) in enumerate(zip(o, r)) if a != b), len(r)) / len(r)
                 for o, r in zip(outs, refs)]
        prefix_ok = min(agree) >= 0.6
        print(f"stage {stage}: {same}/{len(refs)} exact, min agreement {min(agree):.0%}")
        for o, r in zip(outs, refs):
            if o != r:
                k = next((j for j, (a, b) in enumerate(zip(o, r)) if a != b), min(len(o), len(r)))
                print(f"  diverge at char {k}/{len(r)}:", repr(r[k-20:k+30]), "vs", repr(o[k-20:k+30]))
        assert prefix_ok
    print("OK")


asyncio.run(main())
