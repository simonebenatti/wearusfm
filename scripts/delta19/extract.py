"""Frozen EMA inference for DELTA. Reuse the CE19 selection, pilot, inference and cache checks."""
from __future__ import annotations

from dataclasses import asdict
import gc
import math
import time

import numpy as np
import torch

from delta19.jobs import (C0, DELTA, CE19, DELTA_SHA, JOBS, CAMPAIGN, DELTA_PHASE,
                          C0_SHA, C0_PHASE, check_parent, pinned, read, require, sources, write)
from release import eval19618_extract as x

CHECKPOINT = DELTA / "checkpoint.pt"


def recipe():
    base = x._recipe("C0")
    return {**base, "model": {**base["model"], "temporal_delta": True}}


def load_delta(states):
    """Pin the training archive before opening a pickle. Strict teacher only."""
    pinned(DELTA / "phase_receipt.json", DELTA_PHASE)
    phase = read(DELTA / "phase_receipt.json")
    for key, name in (("checkpoint", "checkpoint.pt"), ("summary", "summary.json"), ("config", "config.json")):
        states[key] = x.E.pin_file({**phase["files"][name], "path": str(DELTA / name)})
    require(states["checkpoint"]["sha256"] == DELTA_SHA and not (DELTA / "STOP").exists(), "wrong DELTA")
    cfg = x.config_from_dict(recipe())
    require(x.R.config_to_dict(cfg) == read(DELTA / "config.json") == recipe(), "wrong DELTA config")
    control = x.E.canonical(asdict(x.R.sanity_config().loader))
    actual = x.E.canonical(asdict(cfg.loader))
    require(all(actual[k] == control[k] for k in x.E.PREPROCESSING), "CE19 preprocessing differs")
    scales = x.Q.read_json(states["scales"]["path"])["scales"]
    windows = x.Q.read_json(states["windows"]["path"])["window_s"]
    signature = x.E.canonical(x.R.calibration_signature(cfg, states["manifest"]["path"], scales, windows))
    summary = read(DELTA / "summary.json")
    teacher = phase["observations"]["gates"]["train-start"]["boundary"]["teacher"]
    require(summary["steps"] == 19618 and summary["stopped"] == "max_steps" and summary["world_size"] == 4
            and summary["contrastive"]["final_teacher_sha256"] == teacher
            and summary["contrastive"]["optimizer_updates"] == 19618, "invalid DELTA summary")
    state = torch.load(str(CHECKPOINT), map_location="cpu", mmap=True, weights_only=False)
    require(state["config"] == recipe() and state["step"] == 19618 and state["world_size"] == 4
            and state["ddp_resume_policy"] == "neutral_backward_v1"
            and state["contrastive_state"]["queue"]["last_step"] == 19617
            and state["data_signature"] == signature
            and state["pose_stats_sha256"] == summary["pose_stats_sha256"] == states["pose_stats"]["sha256"],
            "wrong dose, inputs or state")
    return x._load_ema(cfg, state["teacher"], teacher)


def projection(records, elapsed):
    # The old pilot alone underestimated I/O. Use actual CE19 occupancy as a floor.
    reference = read(CE19 / "control/C0-pose/metadata/benchmark.json")["records"]
    require(records and len(reference) == len(records), "missing pilot")
    for new, old in zip(records, reference):
        require(new["group"] == old["group"] == "pose" and new["input"] == old["input"]
                and len(new["seconds"]) == len(old["seconds"]) == 6
                and all(0 < t < math.inf for t in new["seconds"]), "pilot input or timings")
    ratio = sum(sum(row["seconds"]) for row in records) / sum(sum(row["seconds"]) for row in reference)
    needed = math.ceil(elapsed + 300 + 3807 * 1.30 * max(1., ratio))
    return dict(records=records, ratio=ratio, elapsed=elapsed, required_s=needed,
                passed=needed <= JOBS["extract"]["wall_s"])


def run(out, sha, started):
    from delta19.diagnostics import diagnostics, require_same_panel
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and
            torch.cuda.is_bf16_supported() and torch.get_num_threads() == 1, "wrong GPU or thread count")
    check_parent(C0, "C0", "67014911", C0_PHASE, C0_SHA)
    check_parent(DELTA, "DELTA", "421898", DELTA_PHASE, DELTA_SHA)
    plan, refs, states, selected, signature = sources()
    check = diagnostics(C0 / "checkpoint.pt", CHECKPOINT)
    panel = read(out.parents[1] / "verify/out/report.json")["diagnostic_panel"]
    require_same_panel(check["ranks"], panel)
    write(out / "diagnostics.json", check)
    gc.collect()
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    runtime = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), numpy=np.__version__,
                   cuda=torch.version.cuda, torch_threads=torch.get_num_threads(),
                   matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    baseline = read(CE19 / "control/C0-pose/metadata/receipt.json")
    require(runtime == baseline["runtime"], "CE19 numeric environment changed")
    model, guard = load_delta(states)
    require(check["models"]["DELTA"]["teacher_sha256"] == guard["teacher_sha256"] and
            check["models"]["C0"]["teacher_sha256"] == baseline["checkpoint_guard"]["teacher_sha256"],
            "diagnostic and inference EMA differ")
    model.to("cuda")
    records = x._pilot("pose", model, plan, selected)
    pilot = projection(records, time.monotonic() - started)
    write(out / "pilot.json", pilot)
    require(pilot["passed"], "time left after diagnostic and pilot is insufficient")
    x._full(model, "pose", CHECKPOINT, out, plan, selected, sha)
    _, _, _, after, observed = sources()
    require(after == selected and observed == signature, "input changed during evaluation")
    require(not model.training and not any(p.requires_grad for p in model.parameters())
            and x.state_sha256(model.state_dict()) == guard["pre_projection_sha256"], "teacher changed")
    outputs = {}
    fields = dict(protocol=CAMPAIGN, task="pose", arm="DELTA", which="teacher", step=19618,
                  checkpoint_step=19618, checkpoint_sha256=DELTA_SHA, code_sha=sha,
                  model_config=recipe()["model"], pre_projection=True, stats_sha256=states["pose_stats"]["sha256"])
    for split, path in x._paths(out, "pose").items():
        pin = x._pin(path)
        details = x._details(refs[split], "pose", CHECKPOINT, sha)
        x._pose_cache(path, details)
        require(x._pin(path) == pin, "cache changed")
        write(out / (path.name + ".provenance.json"), x._provenance(pin, fields, details))
        outputs[split] = x._output(path, pin)
    x.P.check_unchanged(states)
    require(x.P.code_identity(sha) == sha and not (DELTA / "STOP").exists(), "changed code or STOP")
    return dict(outputs=outputs, raw_inputs=signature, runtime=runtime, teacher=guard, **fields)
