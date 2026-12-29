"""Descriptive A-1, P-2 and P-3 on the prespecified training panel, never on val.

The caller supplies the two authenticated WORK archives. Replay rank streams
sequentially on one GPU. Keep unrounded sums so empty strata and global ratios
can be recovered without averaging ratios across ranks.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import torch

import backbone_delta_check as check
import backbone_delta_gate as gate
import backbone_delta_train as train
from contrastive_numeric_profile import assert_numeric_profile, numeric_profile
from wearusfm.model.pose_head import latent_mean
from wearusfm.training import run as R
from wearusfm.training.jepa import pose_time_valid
from wearusfm.training.pairing import state_sha256


STEP = 19618
BRANCH = {check.PREFIX + part + ".weight" for part in ("conv", "out")}
PINS = {
    "C0": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
    "DELTA": "3f85ff17e8a5c5444da24391a3e50c8ab59935f91dca9f389366e5335548830e",
}
BENCH = "3b418da5aabd6af0d526d635f5f0ce5ef48f167eaba999106701be3ec676a856"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _branch_state(named, state):
    # run.train constructs AdamW with one group, iterating the trainable
    # parameters of this student. Its layout is independently checked below.
    groups = state["optimizer"]["param_groups"]
    names = [name for name, _ in named]
    _require(len(groups) == 1 and groups[0]["params"] == list(range(len(names)))
             and groups[0].get("param_names", names) == names, "unexpected AdamW layout")
    ids = dict(zip(names, groups[0]["params"]))
    _require({n for n in ids if n.startswith(check.PREFIX)} == BRANCH, "wrong DELTA parameters")
    result = {}
    for name in sorted(BRANCH):
        initial = dict(named)[name].detach()
        student, teacher = state["student"][name], state["teacher"][name]
        moments = state["optimizer"]["state"][ids[name]]
        m, v = moments["exp_avg"], moments["exp_avg_sq"]
        _require(all(t.shape == initial.shape and t.dtype == initial.dtype and torch.isfinite(t).all()
                     for t in (student, teacher, m, v)), f"invalid state for {name}")
        _require(float(moments["step"]) == STEP and (v >= 0).all() and (v > 0).any(), f"invalid Adam moments for {name}")
        _require(not torch.equal(teacher, initial) and not torch.equal(student, initial)
                 and not torch.equal(student, teacher), f"unchanged or identical DELTA state for {name}")
        result[name] = dict(
            adam_step=STEP, initial_sha256=state_sha256(initial), teacher_sha256=state_sha256(teacher),
            numel=initial.numel(), teacher_changed_elements=int((teacher != initial).sum()),
            teacher_displacement_l2=float((teacher.double() - initial.double()).norm()),
            student_displacement_l2=float((student.double() - initial.double()).norm()),
            adam_first_l2=float(m.double().norm()), adam_second_l2=float(v.double().norm()))
    return result


def _load(arm, cfg, checkpoint, device):
    _require(R.sha256_file(checkpoint) == PINS[arm], f"unexpected {arm} checkpoint")
    state = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=False)
    model, _ = check.initialize(cfg)
    _require(state["step"] == STEP and state["world_size"] == 4 and state["config"] == R.config_to_dict(cfg)
             and state_sha256(model.state_dict()) == state["contrastive_initial_sha256"],
             f"unexpected {arm} dose, config or production initialization")
    report = dict(checkpoint_sha256=PINS[arm], teacher_sha256=state_sha256(state["teacher"]),
                  initial_sha256=state["contrastive_initial_sha256"])
    if arm == "DELTA":
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        # The training recipe records the DELTA layout under the C0 objective.
        layout = gate._load(checkpoint.parent, "C0", STEP, 0, 4, "initial")
        gate._inventory(layout["layout"], named)
        report.update(layout_sha256=layout["layout_sha256"], branch_weights=_branch_state(named, state))
    model.load_state_dict(state["teacher"], strict=True)
    return model.requires_grad_(False).eval().to(device), report


def _capture(model, inp, visible):
    # The last block returns z before addition and final LayerNorm. Hooks
    # capture both inputs to the sum in the very same call to encode().
    values, hooks = {}, []
    backbone = model.backbone
    if backbone.temporal_delta is not None:
        for name, layer in (("z", backbone.blocks[-1]), ("delta", backbone.temporal_delta)):
            def capture(module, args, output, key=name):
                values[key] = output
            hooks.append(layer.register_forward_hook(capture))
    try:
        enc = model.encode(inp, visible)
    finally:
        for hook in hooks:
            hook.remove()
    values.update(pred=model.pose_head(latent_mean(enc.z)), visible=enc.visible,
                  key=enc.key_time_valid, real=pose_time_valid(enc.patch_valid, inp.counts))
    _require(all(torch.isfinite(t).all() for t in values.values() if t.is_floating_point()),
             "nonfinite teacher output")
    return values


def _groups(masked, full, counts):
    # model.encode uses implicit consecutive positions. A local output at t
    # needs keys t-3..t. For extended visibility use t-5..t+2, clipping to
    # each real signal, so a change into padding is never counted.
    real = full["real"]
    _require(torch.equal(real, masked["real"]) and not (masked["visible"] & ~full["visible"]).any(),
             "inconsistent visibility across encodes")
    def support(v):
        return torch.nn.functional.pad(v, (3, 0)).unfold(1, 4, 1).all(-1)

    complete, common = support(full["key"]), support(masked["key"])
    _require(not (common & ~complete).any(), "masked-only support")
    change = torch.stack([x[:, 1:].ne(x[:, :-1]).any(0) for x in masked["visible"].split(counts)])
    change &= real[:, 1:] & real[:, :-1]
    core = torch.nn.functional.pad(change, (3, 0)).unfold(1, 3, 1).any(-1)
    extended = torch.nn.functional.pad(change, (5, 2)).unfold(1, 7, 1).any(-1)
    inner = torch.nn.functional.pad(real, (5, 2)).unfold(1, 8, 1).all(-1)
    groups = {"common": common, "changed": common & core, "stable": common & ~core}
    for side, region in (("interior", inner), ("edge", ~inner)):
        for mode, subset in (("changed", core), ("stable_extended_change", ~core & extended),
                             ("stable_extended_stable", ~core & ~extended)):
            groups[side + "_" + mode] = common & region & subset
    return groups, complete & ~common


def _sums(outputs, counts, pose):
    masked, full = outputs["DELTA"]
    groups, full_only = _groups(masked, full, counts)
    groups["full_only"] = full_only
    for x, y in zip(outputs["C0"], outputs["DELTA"]):
        _require(all(torch.equal(x[k], y[k]) for k in ("key", "real", "visible")), "different visibility between arms")
    # FP64 differences and sums across features and slots precede grouping.
    fields = {}
    for mode, x in (("masked", masked), ("full", full)):
        for name in ("delta", "z"):
            fields[mode + "_" + name + "_sq"] = x[name].double().square().sum((-1, -2))
    fields["diff_sq"] = (masked["delta"].double() - full["delta"].double()).square().sum((-1, -2))
    # A pose target can remain valid during a slab. Retain the all-valid RMS
    # in addition to the narrower RMS on common local support.
    valid = torch.zeros_like(masked["pred"], dtype=torch.bool)
    if pose is not None:
        _, target_valid, std = pose
        valid = target_valid & (full["real"] & masked["real"])[..., None]
        _require(torch.isfinite(std).all() and (std > 0).all(), "invalid angle scale")
        for arm, (m, f) in outputs.items():
            degrees = torch.rad2deg((m["pred"].double() - f["pred"].double()) * std[:, None, :].double())
            fields[arm + "_deg_sq"] = degrees.masked_fill(~valid, 0.).square().sum(-1)
    else:
        for arm in outputs:
            fields[arm + "_deg_sq"] = torch.zeros_like(fields["diff_sq"])
    stats = {}
    for name, group in {**groups, "all_real": full["real"]}.items():
        stats[name] = dict(centers=int(group.sum()), pose_cells=int(valid[group].sum()))
        for key, values in fields.items():
            if key.endswith("_deg_sq") or name not in ("all_real", "full_only"):
                stats[name][key] = float(values[group].sum())
    return stats, state_sha256(dict(groups=groups, pose_valid=valid, real=full["real"]))


def _aggregate(parts):
    def ratio(a, b):
        return math.sqrt(a / b) if b else None

    summary = {}
    for name, row in parts[0].items():
        s = {k: sum(p[name][k] for p in parts) for k in row}
        if "full_z_sq" in s:
            s["masked_delta_over_z"] = ratio(s["masked_delta_sq"], s["masked_z_sq"])
            s["full_delta_over_z"] = ratio(s["full_delta_sq"], s["full_z_sq"])
            s["delta_difference_over_full_z"] = ratio(s["diff_sq"], s["full_z_sq"])
        for arm in ("C0", "DELTA"):
            s[arm + "_prediction_rms_deg"] = ratio(s[arm + "_deg_sq"], s["pose_cells"])
        summary[name] = s
    return summary


def _first_keys(root):
    # The trainer concatenates each rank's eight origins in rank order.
    origin = root / "origin_sessions.json"
    _require(R.sha256_file(origin) == gate.SESSIONS, "changed training session index")
    names = json.loads(origin.read_bytes())
    with (root / "metrics.jsonl").open("rb") as stream:
        first = json.loads(stream.readline())
    _require(first["step"] == 1 and len(first["origin"]) == 32, "invalid first training row")
    return [(names[i], trial, start) for i, trial, start in first["origin"]]


def _draw(cfg, index, scales, window_s, expected, rank, device):
    stream = R.BatchStream(index, cfg.loader, 8, cfg.seed, scales, window_s, rank=rank, segment=cfg.stream_segment)
    batch = next(iter(stream))
    _require(batch.index == 0 and len(batch.windows) == len(batch.rows) == 8, "wrong replay panel")
    keys = [(R._session_key(r), w.trial, w.start, w.stop) for r, w in zip(batch.rows, batch.windows)]
    _require([key[:3] for key in keys] == expected[8*rank:8*rank+8], f"wrong origins for rank {rank}")
    inp, visible, _ = R._to_device(*R.L.to_model_inputs(batch), device)
    return batch, keys, inp, visible


def preflight(delta_checkpoint: Path):
    """Check all four mixed-data rank batches on CPU before allocating a GPU."""
    cfg = train.phase_config("train-start")
    manifest, roots, scales, window_s, _ = train.checked_inputs(cfg)
    index = R.load_index(manifest, roots, cfg.datasets, cfg.nested)
    expected = _first_keys(Path(delta_checkpoint).parent)
    panel = []
    for rank in range(4):
        _, keys, _, visible = _draw(cfg, index, scales, window_s, expected, rank, "cpu")
        panel.append(dict(rank=rank, keys_sha256=state_sha256(keys), mask_sha256=state_sha256(visible)))
    return panel


def require_same_panel(ranks, panel):
    _require(len(panel) == len(ranks) == 4 and [r["rank"] for r in ranks] == list(range(4))
             and panel == [{k: r[k] for k in ("rank", "keys_sha256", "mask_sha256")} for r in ranks],
             "CPU and GPU training panels differ")


@torch.no_grad()
def diagnostics(c0_checkpoint: Path, delta_checkpoint: Path, device: str = "cuda") -> dict:
    """One GPU, four first batches. No model selection, training or validation data."""
    _require(torch.device(device).type == "cuda", "A-1 requires the CUDA production profile")
    cfg = train.phase_config("train-start")
    manifest, roots, scales, window_s, provenance = train.checked_inputs(cfg)
    index = R.load_index(manifest, roots, cfg.datasets, cfg.nested)
    bench = train.ROOT / "results/infra/backbone_delta_20261217/restart_20261226/bench_receipt.json"
    _require(R.sha256_file(bench) == BENCH, "changed replay reference")
    reference = json.loads(bench.read_bytes())["observations"]["gates"]["bench-resume"]["channel_changes"]
    expected = _first_keys(Path(delta_checkpoint).parent)
    models, identity, ranks = {}, {}, []
    with numeric_profile(require_cuda=True), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for arm, path in (("C0", c0_checkpoint), ("DELTA", delta_checkpoint)):
            arm_cfg = replace(cfg, model=replace(cfg.model, temporal_delta=arm == "DELTA"))
            models[arm], identity[arm] = _load(arm, arm_cfg, Path(path), device)
        for rank in range(4):
            batch, keys, inp, visible = _draw(cfg, index, scales, window_s, expected, rank, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flags = assert_numeric_profile(require_autocast=True)
                outputs = {arm: (_capture(model, inp, visible), _capture(model, inp, None))
                           for arm, model in models.items()}
            stats, support_sha = _sums(outputs, inp.counts, R._pose_tensors(batch, device))
            _require(all(stats[key]["centers"] == reference[rank][key]["n"] for key in ("changed", "stable")),
                     f"channel_check support differs at rank {rank}")
            ranks.append(dict(rank=rank, windows=len(keys), keys_sha256=state_sha256(keys),
                              mask_sha256=state_sha256(visible), support_sha256=support_sha,
                              effective_mask_sha256=state_sha256([v["visible"] for v in outputs["DELTA"]]),
                              sums=stats))
            del outputs
    result = dict(scope="A-1 P-2 P-3 descriptive training replay", step=STEP, profile=flags, models=identity,
                  inputs=provenance["input_sha256"], seed=cfg.seed, ranks=ranks,
                  aggregate=_aggregate([r["sums"] for r in ranks]))
    json.dumps(result, allow_nan=False)
    return result
