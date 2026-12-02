"""Variante del test Gloo del candidato: ripresa a politica SPENTA (e, per controllo, ACCESA) contro il continuo.

Uso: python variante_gloo.py <tmpdir> <bucket_cap_mb|default> <arms comma> <modes comma>
Non modifica il clone: importa src/ e tests/cpu/ via PYTHONPATH.
"""
import json
import shutil
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_contrastive_runtime import _config
from test_pose_training import _pose_setup
from wearusfm.training import run as trainer

SCIENTIFIC_CHECKPOINT = (
    "student", "teacher", "optimizer", "step", "alarm_counts", "stream", "data_signature",
    "contrastive_state", "contrastive_initial_sha256", "contrastive_provenance",
    "world_size", "rank_rng", "torch_rng", "pose_stats_sha256",
)


def diff_nested(a, b, path, out):
    if isinstance(a, torch.Tensor):
        if not (isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype):
            out.append((path, "type/shape"))
        elif not torch.equal(a, b):
            if a.is_floating_point():
                d = (a.double() - b.double()).abs()
                rel = (d / b.double().abs().clamp_min(1e-30)).max().item()
                out.append((path, f"max_abs={d.max().item():.3e} max_rel={rel:.3e} n={int((d > 0).sum())}/{d.numel()}"))
            else:
                out.append((path, "int differ"))
    elif isinstance(a, dict):
        if set(a) != set(b):
            out.append((path, f"keys {sorted(set(a) ^ set(b), key=str)}"))
        for k in a:
            if k in b:
                diff_nested(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            out.append((path, "len/type"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff_nested(x, y, f"{path}[{i}]", out)
    else:
        try:
            same = a == b
            if not isinstance(same, bool):
                same = bool(same.all()) if hasattr(same, "all") else bool(same)
        except Exception:
            same = repr(a) == repr(b)
        if not same:
            out.append((path, f"{a!r:.60} != {b!r:.60}"))


def run_one(cfg, root, manifest, out, ctx, cap, info, **kw):
    wrap = trainer._ddp_wrap
    calls = []

    def observe(student, c, cx, device):
        if cap == "default":
            ddp = wrap(student, c, cx, device)
        else:
            from torch.nn.parallel import DistributedDataParallel
            ddp = DistributedDataParallel(trainer._Objective(student), device_ids=None, bucket_cap_mb=float(cap))
        student.anchor_heads.rms.bias.register_hook(lambda g: calls.append(None))
        info["ddp"] = ddp
        return ddp

    with patch.object(trainer, "_ddp_wrap", observe):
        s = trainer.train(cfg, manifest, [root], out, device="cpu", dist=ctx, log=lambda _: None, **kw)
    d = info["ddp"]._get_ddp_logging_data()
    info["log"] = {k: d.get(k) for k in ("bucket_sizes", "rebuilt_bucket_sizes", "has_rebuilt_buckets", "num_buckets_reduced",
                                           "bucket_cap_bytes", "rebuilt_per_bucket_param_indices") if k in d}
    info["keys"] = sorted(d)
    return s, len(calls)


def worker(rank, tmp, root, manifest, pose, cap, arms, modes):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp / "store").as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=300))
    report = {}
    try:
        ctx = trainer.DistContext(rank, 4, rank)
        for arm in arms:
            cfg = _config(pose, arm)
            cfg = replace(cfg, model=replace(cfg.model, muscle_dropout=.25),
                          schedule=replace(cfg.schedule, keep_checkpoints=(2, 3)))
            import os
            if os.environ.get("PREFETCH") == "1":
                cfg = replace(cfg, prefetch=True)
            if os.environ.get("GC") == "1":
                cfg = replace(cfg, model=replace(cfg.model, grad_checkpoint=True))
            if rank == 0 and arm == arms[0]:
                print("cfg prefetch", cfg.prefetch, "grad_checkpoint", cfg.model.grad_checkpoint, "accum", cfg.accum_steps, flush=True)
            for mode in modes:
                warm = mode == "on"
                full = tmp / arm / f"continuous_{mode}"
                split = tmp / arm / f"resumed_{mode}"
                i1, i2 = {}, {}
                s1, n1 = run_one(cfg, root, manifest, full, ctx, cap, i1, contrastive_resume_warmup=warm)
                if rank == 0:
                    split.mkdir()
                    shutil.copyfile(full / "checkpoint_step0000002.pt", split / "checkpoint.pt")
                dist.barrier()
                s2, n2 = run_one(cfg, root, manifest, split, ctx, cap, i2, contrastive_resume_warmup=warm)
                report[f"{arm}/{mode}"] = {"backward_full": n1, "backward_resumed": n2,
                                           "ddp_full": i1["log"], "ddp_resumed": i2["log"]}
                if rank == 0:
                    report["_keys"] = i1["keys"]
        (tmp / f"report.rank{rank}.json").write_text(json.dumps(report, indent=1, default=str))
    finally:
        dist.destroy_process_group()


def metrics(folder):
    return [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]


def main():
    tmp = Path(sys.argv[1]); tmp.mkdir(parents=True)
    cap = sys.argv[2]
    arms = sys.argv[3].split(",")
    modes = sys.argv[4].split(",")
    root, manifest, pose = _pose_setup(tmp)
    mp.spawn(worker, args=(tmp, root, manifest, pose, cap, arms, modes), nprocs=4, join=True)
    rep = json.loads((tmp / "report.rank0.json").read_text())
    print("DDP logging keys:", rep.pop("_keys"))
    for k, v in rep.items():
        print(k, json.dumps(v))
    for arm in arms:
        for mode in modes:
            full = tmp / arm / f"continuous_{mode}"
            split = tmp / arm / f"resumed_{mode}"
            for fn in ("checkpoint_step0000003.pt", "checkpoint.pt"):
                a = torch.load(full / fn, weights_only=False)
                b = torch.load(split / fn, weights_only=False)
                out = []
                for key in SCIENTIFIC_CHECKPOINT:
                    diff_nested(a[key], b[key], key, out)
                extra = sorted(set(a) ^ set(b))
                excl = []
                for key in sorted(set(a) & set(b)):
                    if key not in SCIENTIFIC_CHECKPOINT:
                        o = []
                        diff_nested(a[key], b[key], key, o)
                        if o:
                            excl.append(key)
                print(f"[{arm} {mode} {fn}] scientific diffs: {len(out)}; non-scientific keys differing: {excl}; key xor: {extra}")
                for p, m in out[:12]:
                    print("   ", p, m)
                if len(out) > 12:
                    print("    ...", len(out) - 12, "more")
            rm = metrics(split)
            fm = metrics(full)[-2:]
            bad = [(r["step"], k) for r, f in zip(rm, fm) for k in r if k in f and r[k] != f[k] and k not in ("elapsed_s", "time", "wall_s", "step_s")]
            print(f"[{arm} {mode}] metric rows {[r['step'] for r in rm]}; differing metric keys: {bad[:15]}")


if __name__ == "__main__":
    main()
