"""Read-only postconditions of the four temporal delta phases after torchrun."""
import hashlib
import os
from pathlib import Path
import re
import statistics

import torch

import backbone_delta_train as train
from backbone_delta_check import PREFIX, initialize
from contrastive_numeric_profile import assert_numeric_flags
from contrastive_prepare import _read, _read_json_line
from contrastive_target_resume import checkpoint, file_sha
from release.contrastive_extension_readout import _canonical, _check_update, _coverage, _require_fields
from release.contrastive_long_evidence import checked_recipes
from release.contrastive_long_readout import BOUNDARY, POLICY
from wearusfm.training.contrastive_objectives import ContrastiveConfig
from wearusfm.training.ddp_layout import _load, _path
from wearusfm.training.pairing import state_sha256
from wearusfm.training.run import config_to_dict


# SHA256 of concatenated canonical 'origin' arrays from benchmark_execution_20261121/C0.
ORIGINS = {544: "0c978cf98f779cf3b949fc211cba9cf172296f5f82dbda237034639c0cf46e69",
           576: "c23b9c27199dbb139e3842dcd18c24187480ad5e9bead827c35a93a7fe17aaac"}
SESSIONS = "aa837c099d43b4e52bba68b31aabc4e0d40a385c7291dffd2a0ebee600e4dc9d"


def _inventory(layout, params):
    remaining = dict(enumerate(params))
    if len(remaining) != 272:
        raise ValueError("expected 272 trainable tensors")
    for idx, bucket in enumerate(layout):
        if bucket["index"] != idx or not bucket["members"]:
            raise ValueError("unordered or empty DDP bucket")
        end = 0
        for row in bucket["members"]:
            pid = row["id"]
            if type(pid) is not int or pid not in remaining:
                raise ValueError("unknown or duplicate DDP parameter")
            name, tensor = remaining.pop(pid)
            _require_fields(row, {"name": name, "numel": tensor.numel()}, f"DDP tensor {pid}")
            offset = row["offset"]
            if bucket["dtype"] != str(tensor.dtype) or type(offset) is not int or offset < end:
                raise ValueError(f"invalid DDP dtype or offset for {name}")
            end = offset + tensor.numel()
            if end * tensor.element_size() > bucket["bytes"]:
                raise ValueError(f"DDP tensor outside bucket: {name}")
    if remaining:
        raise ValueError("incomplete DDP inventory")


def _ddp(out, cfg, start, params):
    updates = {step: "initial" for step in cfg.schedule.keep_checkpoints if step <= (start or cfg.max_steps)}
    if start:
        updates[start + 1] = "resume"
    expected = {_path(out, step, rank) for step in updates for rank in range(4)}
    if set(out.glob("ddp_layout.*.json")) != expected:
        raise ValueError("unexpected DDP layout receipt set")
    signature = None
    for step, kind in updates.items():
        for rank in range(4):
            rec = _load(out, "C0", step, rank, 4, kind)
            if signature is None:
                _inventory(rec["layout"], params)
                signature = rec["layout_sha256"]
            elif signature != rec["layout_sha256"]:
                raise ValueError(f"DDP layout changed at {step} rank {rank}")
    return signature


def _warmup(out, start, parent):
    paths = [out / f"ddp_resume_warmup.step{start+1:07d}.rank{r}.json" for r in range(4)] if start else []
    if set(out.glob("ddp_resume_warmup.*.json")) != set(paths):
        raise ValueError("unexpected warm-up receipts")
    for rank, path in enumerate(paths):
        rec = _read(path)
        _require_fields(rec, {"schema": POLICY, "arm": "C0", "world_size": 4, "rank": rank, "update": start + 1,
                              "backward_failure": None, "boundary_failure": None, "failure": None}, "DDP warm-up")
        before = rec["before"]
        if (set(before) != BOUNDARY or before["grad_none"] is not True or _canonical(before) != _canonical(rec["after"])
                or any(not re.fullmatch("[0-9a-f]{64}", before[k]) for k in BOUNDARY - {"grad_none"})):
            raise ValueError(f"non-neutral or incomplete DDP warm-up rank {rank}")
        # run.train applies the next LR before this receipt, so the optimizer
        # fingerprint is only comparable within the neutral backward.
        _require_fields(before, {k: parent["boundary"][k] for k in ("student", "teacher")},
                        "warm-up boundary vs checkpoint")


def _metrics(out, cfg, start, parent, elapsed):
    objective = ContrastiveConfig(**cfg.contrastive)
    sha, origins = hashlib.sha256(), hashlib.sha256()
    times = []
    if file_sha(out / "origin_sessions.json") != SESSIONS:
        raise ValueError("session order differs from C0")
    with (out / "metrics.jsonl").open("rb") as stream:
        for step in range(1, cfg.max_steps + 1):
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError(f"missing or truncated metrics at {step}")
            sha.update(line)
            if step == start and sha.hexdigest() != parent["metrics_sha256"]:
                raise ValueError("metrics prefix changed after restart")
            row = _read_json_line(line)
            _check_update(row, step, cfg, objective)
            origins.update(_canonical(row["origin"]).encode())
            if step in ORIGINS and origins.hexdigest() != ORIGINS[step]:
                raise ValueError(f"data order differs from C0 through update {step}")
            if row["grad_norm"] <= 0 or row["t_step_s"] <= 0:
                raise ValueError(f"invalid gradient or duration at {step}")
            if step > start + 8:
                times.append(row["t_step_s"])
        if stream.read(1):
            raise ValueError("metrics past endpoint")
    # 32-step restart is diagnostic-heavy. Keep the end-to-end rate separate for that phase.
    mean = elapsed / (cfg.max_steps - start)
    median = statistics.median(times)
    return {"metrics_sha256": sha.hexdigest(), "origin_sha256": origins.hexdigest(), "elapsed_s": elapsed,
            "seconds_per_step": max(median, mean) if cfg.max_steps - start > 32 else median,
            "median_s": median, "p90_s": statistics.quantiles(times, n=10, method="inclusive")[-1]}


def _checkpoint(path, cfg, summary, params):
    state = checkpoint(path)
    c = summary["contrastive"]
    _require_fields(state, {"step": cfg.max_steps, "world_size": 4, "config": config_to_dict(cfg),
                            "ddp_resume_policy": POLICY, "contrastive_initial_sha256": c["initial_sha256"],
                            "contrastive_provenance": c["provenance"], "pose_stats_sha256": summary["pose_stats_sha256"]},
                    "checkpoint")
    if (len(state["rank_rng"]) != 4 or any(not torch.is_tensor(row[key]) for row in state["rank_rng"]
                                          for key in ("torch_rng", "cuda_rng"))
            or state["contrastive_state"]["queue"]["last_step"] != cfg.max_steps - 1):
        raise ValueError("missing rank RNG or wrong queue step")
    boundary = {key: state_sha256(state[key]) for key in ("student", "teacher")}
    for owner in ("student", "teacher"):
        if boundary[owner] != c[f"final_{owner}_sha256"]:
            raise ValueError(f"checkpoint {owner} differs from summary")
    for pid, (name, tensor) in enumerate(params):
        if not name.startswith(PREFIX):
            continue
        moment = state["optimizer"]["state"][pid]
        student, teacher = state["student"][name], state["teacher"][name]
        if (moment["step"].item() != cfg.max_steps or torch.equal(student, teacher)
                or not (moment["exp_avg_sq"] > 0).any() or torch.equal(student, tensor)
                or any(t.shape != tensor.shape or not torch.isfinite(t).all()
                       for t in (student, teacher, moment["exp_avg"], moment["exp_avg_sq"]))):
            raise ValueError(f"invalid delta Adam/EMA state for {name}")
    return boundary


def _profiles(out, phase, cfg, initial_sha, provenance, checkpoint_sha):
    reference = checked_recipes()[0]["initial_state_sha256"]
    paths = [out / f"delta.{phase}.rank{r}.json" for r in range(4)]
    if set(out.glob(f"delta.{phase}.rank*.json")) != set(paths):
        raise ValueError("unexpected numeric profile receipt set")
    peaks, changes = [], []
    for rank, path in enumerate(paths):
        rec = _read(path)
        _require_fields(rec, {"status": "PASSED", "phase": phase, "steps": cfg.max_steps,
                              "world_size": 4, "rank": rank, "config_sha256": train.config_sha256(cfg),
                              "provenance": provenance}, f"profile rank {rank}")
        _require_fields(rec["initial"], {"trainable_tensors": [270, 272], "cpu_rng_equal": True,
                        "z_bitwise_equal": True, "matches_leonardo_initial": True,
                        "cohort_initial_sha256": reference, "delta_shared_sha256": reference,
                        "c0_initial_sha256": reference, "delta_initial_sha256": initial_sha}, "C0 initialization")
        assert_numeric_flags(rec["flags"])
        if rank == 0 and rec["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("checkpoint hash differs from rank 0")
        peak = rec["peak_memory_bytes"]
        if type(peak) is not int or peak <= 0:
            raise ValueError("invalid GPU memory")
        peaks.append(peak / 2**30)
        if phase == "bench-resume":
            changes.append(rec["channel_changes"])
    return {"peak_memory_gib": max(peaks), "rank_peak_gib": peaks, "channel_changes": changes}


def verify_phase(out: Path, phase: str) -> dict:
    """Check all ranks; the caller persists the result in gate.{phase}.json."""
    out = Path(out)
    cfg = train.phase_config(phase)
    parent_phase = phase.replace("-resume", "-start")
    start = train.STEPS[parent_phase] if parent_phase != phase else 0
    parent = _read(out / f"gate.{parent_phase}.json") if start else {}
    summary = _read(out / "summary.json")
    if ((out / "STOP").exists() or summary["elapsed_s"] <= 0
            or _canonical(_read(out / "config.json")) != _canonical(config_to_dict(cfg))):
        raise ValueError("STOP, invalid elapsed time or changed recipe")
    job = train.input_job()
    pins = {k: v["sha256"] for k, v in job["inputs"].items()}
    provenance = {"source_sha256": train.source_sha256(), "deploy_sha": os.environ["WEARUSFM_CODE_SHA"],
                  "input_sha256": pins, "calibration_sha256": job["calibration_report"]["sha256"],
                  "cohort_sha256": job["cohort"]["sha256"]}
    warm = {"policy": POLICY, "checkpoint_step": start or None, "applied_before_update": start + 1 if start else None}
    _require_fields(summary, {"stopped": "max_steps", "steps": cfg.max_steps, "world_size": 4, "workers_per_rank": 6,
                              "batch_per_process": 8, "prefetch": True, "accum_steps": 1, "micro_batch": 8,
                              "pose_stats_sha256": pins["pose_stats"], "contrastive_resume_warmup": warm,
                              "parameters": 28657437}, "summary")
    _require_fields(summary["code"], {"sha": provenance["deploy_sha"]}, "deployment")
    model = initialize(cfg)[0]
    initial_sha = state_sha256(model.state_dict())
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    c = summary["contrastive"]
    _require_fields(c, {"config": cfg.contrastive, "optimizer_updates": cfg.max_steps, "initial_sha256": initial_sha,
                        "queue_last_step": cfg.max_steps - 1, "provenance": provenance}, "C0 summary")
    layout_sha = _ddp(out, cfg, start, params)
    if start:
        _require_fields(parent, {"status": "PASSED", "phase": parent_phase, "steps": start,
                                 "initial_sha256": initial_sha, "layout_sha256": layout_sha}, "parent receipt")
    _warmup(out, start, parent)
    path = out / "checkpoint.pt"
    checkpoint_sha = file_sha(path)
    profiles = _profiles(out, phase, cfg, initial_sha, provenance, checkpoint_sha)
    if not 0 < summary["gpu_max_memory_gib"] <= profiles["peak_memory_gib"] + 1e-5:
        raise ValueError("GPU memory differs from rank receipts")
    return {"status": "PASSED", "phase": phase, "steps": cfg.max_steps, "trainable_tensors": len(params),
            "initial_sha256": initial_sha, "layout_sha256": layout_sha, "checkpoint_sha256": checkpoint_sha,
            "coverage": _coverage(c, {"coverage_completed_blocks": []}, cfg.max_steps),
            "boundary": _checkpoint(path, cfg, summary, params),
            **_metrics(out, cfg, start, parent, summary["elapsed_s"]), **profiles}
