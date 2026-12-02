"""Esperimento del revisore: ripresa da un checkpoint scritto a FINE JOB (max_steps), come in produzione."""
import json, shutil, sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import torch, torch.distributed as dist, torch.multiprocessing as mp
from test_contrastive_runtime import _config, _same_nested
from test_pose_training import _pose_setup
from wearusfm.training import run as trainer

KEYS = ("student","teacher","optimizer","step","stream","contrastive_state","rank_rng","torch_rng")

def run(rank, tmp, root, manifest, pose, arms):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp/"store").as_uri(), rank=rank, world_size=4, timeout=timedelta(seconds=120))
    ctx = trainer.DistContext(rank, 4, rank)
    kw = dict(device="cpu", dist=ctx, log=lambda _: None)
    try:
        for arm, prefetch in arms:
            cfg = _config(pose, arm)
            cfg = replace(cfg, prefetch=prefetch, model=replace(cfg.model, muscle_dropout=.25),
                          schedule=replace(cfg.schedule, keep_checkpoints=(2,)))
            tag = f"{arm}_pf{int(prefetch)}"
            trainer.train(cfg, manifest, [root], tmp/tag/"continuous", contrastive_resume_warmup=True, **kw)
            # job iniziale che termina a max_steps=2, poi continuazione nello stesso out_dir
            trainer.train(replace(cfg, max_steps=2), manifest, [root], tmp/tag/"split_warm", contrastive_resume_warmup=True, **kw)
            trainer.train(cfg, manifest, [root], tmp/tag/"split_warm", contrastive_resume_warmup=True, **kw)
            trainer.train(replace(cfg, max_steps=2), manifest, [root], tmp/tag/"split_ordinary", contrastive_resume_warmup=False, **kw)
            trainer.train(cfg, manifest, [root], tmp/tag/"split_ordinary", contrastive_resume_warmup=False, **kw)
            dist.barrier()
    finally:
        dist.destroy_process_group()

def cmp(a, b):
    out = {}
    for k in KEYS:
        try:
            _same_nested(a[k], b[k]); out[k] = "same"
        except AssertionError:
            out[k] = "DIFF"
    return out

if __name__ == "__main__":
    tmp = Path(sys.argv[1]); tmp.mkdir(parents=True, exist_ok=False)
    arms = [("CN", True), ("C0", True)]
    root, manifest, pose = _pose_setup(tmp)
    mp.spawn(run, args=(tmp, root, manifest, pose, arms), nprocs=4, join=True)
    for arm, pf in arms:
        tag = f"{arm}_pf{int(pf)}"
        full = torch.load(tmp/tag/"continuous"/"checkpoint.pt", weights_only=False)
        k2 = torch.load(tmp/tag/"continuous"/"checkpoint_step0000002.pt", weights_only=False)
        for leg in ("split_warm", "split_ordinary"):
            s = torch.load(tmp/tag/leg/"checkpoint.pt", weights_only=False)
            print(tag, leg, "final vs continuous:", cmp(full, s))
            mfull = [json.loads(l) for l in (tmp/tag/"continuous"/"metrics.jsonl").read_text().splitlines()]
            ms = [json.loads(l) for l in (tmp/tag/leg/"metrics.jsonl").read_text().splitlines()]
            keys = ("total","grad_norm","contrast_nce","contrast_rnc")
            print("   metrics steps", [r["step"] for r in ms], "equal on", keys, ":",
                  all(r.get(k) == f.get(k) for r, f in zip(ms[-2:], mfull[-2:]) for k in keys))
            print("   receipts", sorted(p.name for p in (tmp/tag/leg).glob("ddp_resume_warmup*")))
