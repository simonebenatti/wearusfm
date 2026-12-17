"""Internal, one torchrun per segment. No submission and no edits to historical releases."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import backbone_delta_check as check
from contrastive_numeric_profile import numeric_profile
from release.contrastive_long_jobs import HISTORICAL, SCRATCH
from wearusfm.training import run as R

STEPS = {"bench-start": 544, "bench-resume": 576, "train-start": 19618, "train-resume": 49046}
RUNS = SCRATCH / "wearusfm_runs/backbone_delta_20261217"
JOB_SHA = "1b73bc31403e9c618db976619211706bf6a30bea7c13c95a43dfd1a98e168436"
RECIPE_SHA = "9928fb826f2f24a4232c2e310f5c22849ed8311da69e657852bbb32a8d16d048"


def config_sha256(cfg):
    raw = json.dumps(R.config_to_dict(cfg), indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def phase_config(phase):
    cfg = check.paired_configs()[1]
    if config_sha256(cfg) != RECIPE_SHA:
        raise ValueError("candidate recipe differs from the frozen 49046 configuration")
    if phase.startswith("bench-"):
        cfg = replace(cfg, schedule=replace(cfg.schedule, keep_checkpoints=(544, 5000, 19618)))
    return replace(cfg, max_steps=STEPS[phase])


def source_sha256():
    paths = list((ROOT / "src/wearusfm").rglob("*.py"))
    paths.extend(ROOT / "scripts" / name for name in (
        "backbone_delta_train.py", "backbone_delta_check.py", "contrastive_prepare.py",
        "contrastive_numeric_profile.py", "release/contrastive_extension_recipe.py",
        "release/contrastive_long_evidence.py", "release/contrastive_long_jobs.py"))
    inventory = {str(p.relative_to(ROOT)): R.sha256_file(p) for p in paths}
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def input_job():
    raw = (HISTORICAL / "benchmark_C0.job.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != JOB_SHA:
        raise ValueError("historical C0 input binding changed")
    return json.loads(raw)


def checked_inputs(cfg):
    deploy = os.environ.get("WEARUSFM_CODE_SHA", "")
    if not re.fullmatch("[0-9a-f]{40}", deploy) or Path(os.environ["WEARUSFM_CODE_DIR"]).resolve() != ROOT:
        raise ValueError("expected the frozen deployment")
    job = input_job()
    paths = {k: Path(v["path"]) for k, v in job["inputs"].items()}
    roots = list(map(Path, job["roots"]))
    if not all(p.is_dir() for p in roots) or paths["pose_stats"] != Path(cfg.loader.pose_root) / "pose_stats.json":
        raise ValueError("missing root or pose mismatch")
    hashes = {k: v["sha256"] for k, v in job["inputs"].items()}
    R.check_input_files(paths["manifest"], paths["window_seconds"], cfg.nested, hashes["manifest"])
    for k in ("window_seconds", "scales", "pose_stats"):
        if R.sha256_file(paths[k]) != hashes[k]:
            raise ValueError(f"{k} differs from C0")
    for k in ("cohort", "calibration_report"):
        if R.sha256_file(ROOT / job[k]["path"]) != job[k]["sha256"]:
            raise ValueError(f"unauthenticated {k}")
    provenance = {"source_sha256": source_sha256(), "deploy_sha": deploy, "input_sha256": hashes,
                  "calibration_sha256": job["calibration_report"]["sha256"], "cohort_sha256": job["cohort"]["sha256"]}
    return (paths["manifest"], roots, json.loads(paths["scales"].read_bytes())["scales"],
            json.loads(paths["window_seconds"].read_bytes())["window_s"], provenance)


def prepare_output(out, phase, initial, provenance):
    """Rank zero owns creation. A continuation can consume only its own first segment."""
    series, mode = phase.split("-")
    if out != RUNS / series or out.is_symlink() or RUNS.is_symlink() or RUNS.parent.is_symlink():
        raise ValueError("unexpected run path")
    if mode == "start":
        out.mkdir(parents=True, exist_ok=False)
        return
    parent = f"{series}-start"
    cfg = phase_config(parent)
    if (out / "STOP").exists() or any(out.glob(f"delta.{phase}.*")):
        raise ValueError("stopped or already resumed")
    for rank in range(4):
        record = json.loads((out / f"delta.{parent}.rank{rank}.json").read_bytes())
        expected = {"status": "PASSED", "phase": parent, "steps": cfg.max_steps, "rank": rank, "world_size": 4,
                    "config_sha256": config_sha256(cfg), "provenance": provenance, "initial": initial}
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("inconsistent start receipt")
        if rank == 0:
            path = out / "checkpoint.pt"
            if path.is_symlink() or R.sha256_file(path) != record["checkpoint_sha256"]:
                raise ValueError("changed parent checkpoint")
            state = torch.load(path, map_location="cpu", weights_only=False)
            if state["step"] != cfg.max_steps or state["config"] != R.config_to_dict(cfg):
                raise ValueError("wrong checkpoint step or configuration")


def channel_statistics(visible, valid, counts, delta, full):
    # Match the conv's four consecutive time points and exclude unsupported transitions.
    support = valid.unfold(1, 4, 1).all(-1)
    changes = torch.stack([(v[:, 1:] != v[:, :-1]).any(0) for v in visible.split(counts)])
    changes = changes.unfold(1, 3, 1).any(-1)
    delta, full = delta[:, 3:].float(), full[:, 3:].float()
    result = {}
    for name, mask in (("changed", support & changes), ("stable", support & ~changes)):
        n = int(mask.sum())
        result[name] = {"n": n}
        for key, x in (("delta_mse", delta), ("full_mse", full), ("difference_mse", delta - full)):
            result[name][key] = float(x[mask].square().mean()) if n else None
    return result


@torch.no_grad()
def channel_check(cfg, checkpoint, manifest, roots, scales, window_s, ctx, device):
    """Descriptive only. Replay each rank's first actual train batch on a disposable student."""
    index = R.load_index(manifest, roots, cfg.datasets, cfg.nested)
    stream = R.BatchStream(index, cfg.loader, cfg.batch_size // ctx.world_size, cfg.seed, scales, window_s,
                           rank=ctx.rank, segment=cfg.stream_segment)
    inp, visible, _ = R._to_device(*R.L.to_model_inputs(next(iter(stream))), device)
    student, _ = check.initialize(cfg)
    student.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["student"])
    student.to(device)
    values = []
    hook = student.backbone.temporal_delta.register_forward_hook(lambda m, args, output: values.append(output))
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            masked = student.encode(inp, visible)
            student.encode(inp)
    finally:
        hook.remove()
    return channel_statistics(masked.visible, masked.key_time_valid, inp.counts, *values)


def execute(args, ctx):
    phase, out = args.phase, args.out_dir
    cfg = phase_config(phase)
    manifest, roots, scales, window_s, provenance = checked_inputs(cfg)
    initial = check.check()
    if not initial["matches_leonardo_initial"] or initial["trainable_tensors"] != [270, 272]:
        raise ValueError("shared initialization differs from production C0")
    if phase.startswith("train-") and initial["delta_initial_sha256"] != os.environ.get("DELTA_INITIAL_SHA256"):
        raise ValueError("candidate initialization differs from the accepted benchmark")
    if ctx.is_main:
        prepare_output(out, phase, initial, provenance)
    torch.distributed.barrier()
    device = f"cuda:{ctx.local_rank}"
    torch.cuda.reset_peak_memory_stats()
    with numeric_profile(require_cuda=True) as flags:
        summary = R.train(cfg, manifest, roots, out, scales=scales, window_s=window_s, device=device,
                          num_workers=6, time_limit_s=args.time_limit_s, dist=ctx, log=lambda m: print(m, flush=True),
                          expected_contrastive_initial_sha256=initial["delta_initial_sha256"],
                          contrastive_provenance=provenance, contrastive_resume_warmup=True)
        if summary.get("steps") != cfg.max_steps or summary.get("stopped") != "max_steps":
            raise RuntimeError("incomplete phase, inspect STOP, metrics and summary")
        torch.distributed.barrier()
        receipt = {"status": "PASSED", "phase": phase, "steps": cfg.max_steps, "rank": ctx.rank,
                   "world_size": ctx.world_size, "initial": initial, "provenance": provenance, "flags": flags,
                   "config_sha256": config_sha256(cfg), "peak_memory_bytes": torch.cuda.max_memory_allocated()}
        if ctx.is_main:
            receipt["checkpoint_sha256"] = R.sha256_file(out / "checkpoint.pt")
        if phase == "bench-resume":
            receipt["channel_changes"] = channel_check(cfg, out / "checkpoint.pt", manifest, roots, scales,
                                                       window_s, ctx, device)
    with (out / f"delta.{phase}.rank{ctx.rank}.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=STEPS, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--time-limit-s", type=int, required=True)
    args = parser.parse_args()
    ctx = R.dist_from_env()
    if args.time_limit_s <= 0 or ctx.world_size != 4 or ctx.rank != ctx.local_rank or not torch.cuda.is_available():
        parser.error("requires four local CUDA ranks and a positive time limit")
    torch.cuda.set_device(ctx.local_rank)
    torch.distributed.init_process_group("nccl")
    try:
        execute(args, ctx)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
