"""Prova B: prefisso dei campi di gradiente fra dosi, keep_checkpoints e codice storico/release (CPU, 2 rank Gloo).

Uso: python prefix_exp.py worker SRC LABEL ARM MAX KEEP WARMUP TRACE ROOT MANIFEST POSE OUT
     python prefix_exp.py compare OUT
"""
from datetime import timedelta
import json
import os
from pathlib import Path
import struct
import sys

FIELDS = ("grad_norm", "grad_clip_factor", "contrast_projector_grad_norm",
          "contrast_global_grad_base", "contrast_global_grad_nce", "contrast_global_grad_rnc",
          "contrast_global_cos_nce_base", "contrast_global_cos_rnc_base",
          "shared_grad_pose", "shared_grad_anchors", "shared_grad_cos")
TOTAL = 40          # schedule WSD comune (analogo di 19.618): decay_start = 32
FILL, RAMP = 2, 3   # rampa contrastiva piccola (analogo di 256/256)


def worker(rank, world, src, label, arm, max_steps, keep, warmup, trace, paths, out):
    import torch
    import torch.distributed as dist
    from dataclasses import replace
    from test_contrastive_runtime import _config
    from wearusfm.training import run as trainer
    assert Path(trainer.__file__).resolve() == (Path(src) / "wearusfm/training/run.py").resolve()
    torch.set_num_threads(1)
    root, manifest, pose = map(Path, paths)
    out = Path(out)
    dist.init_process_group("gloo", init_method=(out / ("gloo_" + label)).as_uri(), rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    ctx = trainer.DistContext(rank, world, rank)
    try:
        cfg = _config(pose, arm)
        c = dict(cfg.contrastive, fill_steps=FILL, ramp_steps=RAMP, grad_every=4, grad_steps=(6,), grad_dense_start=5, grad_dense_end=7)
        cfg = replace(cfg, contrastive=c)
        cfg = trainer.with_wsd(cfg, TOTAL, warmup_steps=2, keep_checkpoints=keep)
        cfg = replace(cfg, max_steps=max_steps, eval_every=1000, pose_grad_every=5)
        kw = {"contrastive_resume_warmup": True} if warmup else {}
        from contextlib import ExitStack
        with ExitStack() as stack:
            if trace:
                import contrastive_target_resume as ctr
                stack.enter_context(ctr.trace_resume_updates(out / label / f"trace-{rank}.jsonl", "continuous",
                                                             fork_step=trace[0], end_step=trace[1]))
            s = trainer.train(cfg, manifest, [root], out / label, dist=ctx, log=lambda _: None, **kw)
        assert s["steps"] == max_steps and s["stopped"] == "max_steps", s
    finally:
        dist.destroy_process_group()


def records(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def compare(a, b, n):
    ra, rb = records(a), records(b)
    count, first = 0, None
    for i in range(n):
        x, y = ra[i], rb[i]
        assert x["step"] == y["step"] == i + 1
        for f in FIELDS:
            if (f in x) != (f in y):
                return count, first or (i + 1, f, "presenza")
            if f in x:
                if struct.pack("!d", x[f]) != struct.pack("!d", y[f]):
                    first = first or (i + 1, f, x[f], y[f])
                count += 1
    return count, first


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        import torch.multiprocessing as mp
        src, label, arm, mx, keep, warm, trace, root, man, pose, out = sys.argv[2:]
        keep = tuple(int(k) for k in keep.split(",") if k)
        trace = tuple(int(k) for k in trace.split(",") if k) or None
        mp.spawn(worker, args=(2, src, label, arm, int(mx), keep, warm == "1", trace, (root, man, pose), out), nprocs=2)
    else:
        out = Path(sys.argv[2])
        n = int(sys.argv[3])
        pairs = json.loads(sys.argv[4])
        for a, b, k in pairs:
            cnt, first = compare(out / a / "metrics.jsonl", out / b / "metrics.jsonl", k)
            print(f"{a} vs {b}: primi {k} passi, {cnt} valori confrontati, prima differenza: {first}")
