"""Scientific postconditions for the two continuations of a 19,618-step arm."""

import hashlib
import json
from pathlib import Path
import re

from contrastive_numeric_profile import assert_numeric_flags
from contrastive_prepare import _read, _read_json_line, config_from_dict, source_digest
from release.contrastive_extension_recipe import PARENTS, recipe, recipe_hashes
from release.contrastive_long_readout import BENCHMARK, BOUNDARY, FIELDS, POLICY, digest
from wearusfm.training.contrastive_objectives import ContrastiveConfig
from wearusfm.training.ddp_layout import _load as _load_layout, verify_layout
from wearusfm.training.ddp_resume import TRAINING_STEPS
from wearusfm.training.run import _lr_at


GLOBAL_GRADIENTS = tuple(name for name in FIELDS if name.startswith("contrast_global_"))
POSE_GRADIENTS = tuple(name for name in FIELDS if name.startswith("shared_grad_"))


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require_fields(data, expected, label):
    for key, value in expected.items():
        if key not in data or _canonical(data[key]) != _canonical(value):
            raise ValueError(f"{label}: wrong or missing {key}")


def _parent(archive, arm, step, release):
    # The controller authenticates this archive and checks accounting before staging it.
    receipt = _read(archive / "phase_receipt.json")
    _require_fields(receipt, {"cell": f"{arm}-{step}", "arm": arm, "endpoint": step,
                              "status": "PASSED", "errors": []}, "previous phase")
    for filename, field in (("summary.json", "resume_summary_sha256"),
                            ("checkpoint.pt", "resume_checkpoint_sha256")):
        if receipt["files"][filename]["sha256"] != release[field]:
            raise ValueError(f"previous {filename} differs from resume pin")
    path = archive / "summary.json"
    if digest(path) != release["resume_summary_sha256"]:
        raise ValueError("previous summary changed")
    summary = _read(path)
    _require_fields(summary, {"stopped": "max_steps", "steps": step, "world_size": 4}, "previous summary")
    if summary["contrastive"]["config"]["arm"] != arm:
        raise ValueError("previous summary identifies another arm")
    return summary["contrastive"], receipt["files"]["metrics.jsonl"]


def _warm_receipts(out, arm, update, parent):
    paths = [out / f"ddp_resume_warmup.step{update:07d}.rank{rank}.json" for rank in range(4)]
    expected = {out / f"ddp_resume_warmup.step{step + 1:07d}.rank{rank}.json"
                for step in TRAINING_STEPS if step < update for rank in range(4)}
    if set(out.glob("ddp_resume_warmup.*.json")) != expected:
        raise ValueError(f"expected exactly four warm-up receipts per restart through update {update}")
    for rank, path in enumerate(paths):
        receipt = _read(path)
        _require_fields(receipt, {"schema": POLICY, "arm": arm, "rank": rank, "world_size": 4,
                                  "update": update, "failure": None, "backward_failure": None,
                                  "boundary_failure": None}, f"warm-up rank {rank}")
        before = receipt.get("before")
        if (not isinstance(before, dict) or set(before) != BOUNDARY or before["grad_none"] is not True
                or _canonical(before) != _canonical(receipt.get("after"))
                or any(not isinstance(before[k], str) or not re.fullmatch(r"[a-f0-9]{64}", before[k])
                       for k in BOUNDARY - {"grad_none"})):
            raise ValueError(f"incomplete or non-neutral warm-up on rank {rank}")
        for model in ("student", "teacher"):
            if before[model] != parent[f"final_{model}_sha256"]:
                raise ValueError(f"{model} at restart differs from previous endpoint on rank {rank}")
    return {path.name: digest(path) for path in paths}


def _profiles(out, endpoint, release, config):
    canonical_sha = hashlib.sha256(_canonical(config).encode()).hexdigest()
    paths = [out / f"numeric_profile.resume{endpoint}.rank{rank}.json" for rank in range(4)]
    if set(out.glob(f"numeric_profile.resume{endpoint}.*.json")) != set(paths):
        raise ValueError(f"expected exactly four numeric profiles at {endpoint}")
    result = {}
    for rank, path in enumerate(paths):
        profile = _read(path)
        _require_fields(profile, {"rank": rank, "world_size": 4, "phase": "resume",
                                  "source_sha256": release["source_sha256"],
                                  "config_sha256": release["config_sha256"],
                                  "config_canonical_sha256": canonical_sha}, f"numeric profile rank {rank}")
        assert_numeric_flags(profile["flags"])
        result[path.name] = digest(path)
    return result


def _coverage(current, parent, endpoint):
    config = current["config"]
    first = config["fill_steps"]
    size = config["coverage_block"]
    count, partial = divmod(endpoint - first, size)
    blocks = current["coverage_completed_blocks"]
    inherited = parent["coverage_completed_blocks"]
    if current["coverage_failed_block"] is not None or len(blocks) != count or blocks[:len(inherited)] != inherited:
        raise ValueError("coverage failure, lost history or incorrect block count")
    for index, block in enumerate(blocks, 1):
        _require_fields(block, {"updates": size, "through_step": first + size * index - 1,
                                "passed": True}, f"coverage block {index}")
    # As in the trainer, the unfinished block is descriptive, not another gate.
    _require_fields(current["coverage_partial_block"], {"updates": partial, "through_step": endpoint - 1},
                    "partial coverage block")
    return {"complete_blocks": count, "partial_updates": partial}


def _check_update(row, step, cfg, objective):
    weights = objective.weights(step - 1)
    if (type(row.get("step")) is not int or row["step"] != step or row.get("windows") != cfg.batch_size
            or row.get("contrast_windows") != cfg.batch_size or row.get("contrastive_calibration_only") is not False
            or "alarm" in row or len(row.get("origin", [])) != cfg.batch_size):
        raise ValueError(f"unexpected training record at update {step}")
    required = ("total", "pose", "contrast_nce", "contrast_rnc", "grad_norm", "grad_clip_factor",
                "contrast_projector_grad_norm", "contrast_nce_weight", "contrast_rnc_weight", "lr")
    if objective.wants_gradients(step - 1):
        required += GLOBAL_GRADIENTS
    if step % cfg.pose_grad_every == 0:
        required += POSE_GRADIENTS
    # _read_json_line rejects duplicate keys, NaN and overflow, including optional diagnostics.
    for field in required:
        if type(row.get(field)) not in (int, float):
            raise ValueError(f"invalid {field} at update {step}")
    if row["lr"] != _lr_at(step - 1, cfg):
        raise ValueError(f"WSD learning rate differs at update {step}")
    if (row["contrast_nce_weight"], row["contrast_rnc_weight"]) != weights:
        raise ValueError(f"contrastive weights differ at update {step}")
    if row["grad_norm"] < 0 or row["grad_clip_factor"] != min(1., cfg.grad_clip / max(row["grad_norm"], 1e-12)):
        raise ValueError(f"invalid clipping at update {step}")


def _authenticate_prefix(stream, start, pin):
    """The parent already passed its own protocol. Verify its exact bytes and line count."""
    sha = hashlib.sha256()
    remaining = pin["bytes"]
    if type(remaining) is not int or remaining <= 0:
        raise ValueError("invalid parent metrics size")
    lines = 0
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise ValueError("truncated parent prefix in metrics")
        lines += chunk.count(b"\n")
        sha.update(chunk)
        remaining -= len(chunk)
    if sha.hexdigest() != pin["sha256"] or lines != start or not chunk.endswith(b"\n"):
        raise ValueError("cumulative metrics differ from the immutable parent prefix")
    return sha


def _metrics(path, start, cfg, parent_pin):
    """Read the cumulative file in one pass, checking the added records in order."""
    objective = ContrastiveConfig(**cfg.contrastive)
    with path.open("rb") as stream:
        sha = _authenticate_prefix(stream, start, parent_pin)
        for step in range(start + 1, cfg.max_steps + 1):
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError(f"missing or truncated metrics at update {step}")
            sha.update(line)
            _check_update(_read_json_line(line), step, cfg, objective)
        if stream.read(1):
            raise ValueError("metrics extend beyond the planned endpoint")
    return {"prefix_sha256": parent_pin["sha256"], "sha256": sha.hexdigest(),
            "steps": [start + 1, cfg.max_steps], "updates": cfg.max_steps - start,
            "first_lr": _lr_at(start, cfg), "last_lr": _lr_at(cfg.max_steps - 1, cfg)}


def _phase_inputs(out, arm, endpoint, release, parent_archive):
    if arm not in ("C0", "CN", "CR") or type(endpoint) is not int or endpoint not in PARENTS:
        raise ValueError("unknown continuation cell")
    start = PARENTS[endpoint]
    if (out / "STOP").exists():
        raise ValueError("trainer left a STOP marker")
    _require_fields(release, {"arm": arm, "endpoint": endpoint, "phase": "resume", "ddp_resume_policy": POLICY,
                              "source_sha256": source_digest(),
                              "config_sha256": recipe_hashes()[f"{arm}.{endpoint}.config.json"]}, "release")
    return _parent(Path(parent_archive), arm, start, release)


def _output_recipe(out, arm, endpoint):
    config = _read(out / "config.json")
    if _canonical(config) != _canonical(recipe(arm, endpoint)):
        raise ValueError("output recipe differs from the frozen continuation")
    return config


def _first_row(path, start, pin):
    """Stop at the first new record. A concurrent append can leave a partial line."""
    with path.open("rb") as stream:
        _authenticate_prefix(stream, start, pin)
        line = stream.readline()
    if not line.endswith(b"\n"):
        return None
    row = _read_json_line(line)
    if not isinstance(row, dict):
        raise ValueError("first update is not a training record")
    return row


def verify_first_update(out, arm, endpoint, release, parent_archive):
    """Verify the lead continuation before admitting the other arms at the same dose."""
    out = Path(out)
    parent, pin = _phase_inputs(out, arm, endpoint, release, parent_archive)
    start = PARENTS[endpoint]
    update = start + 1
    result = {"arm": arm, "endpoint": endpoint, "update": update}
    row = _first_row(out / "metrics.jsonl", start, pin)
    if row is None:
        return {**result, "status": "WAITING_FIRST_UPDATE"}
    config = _output_recipe(out, arm, endpoint)
    cfg = config_from_dict(config)
    _check_update(row, update, cfg, ContrastiveConfig(**cfg.contrastive))

    # The closing layout of this phase does not exist yet. Check its first real
    # reduction against the complete, validated chain through the parent.
    layout = verify_layout(out, arm, start, benchmark_dir=BENCHMARK / arm)
    for rank in range(4):
        observed = _load_layout(out, arm, update, rank, 4, "resume")
        if observed["layout_sha256"] != layout["layout_sha256"]:
            raise ValueError(f"first DDP layout differs at update {update}, rank {rank}")
    return {**result, "status": "FIRST_UPDATE_VERIFIED", "prefix_sha256": pin["sha256"],
            "profiles": _profiles(out, endpoint, release, config),
            "O-A": {**layout, "updates": [*layout["updates"], update]},
            "O-C": _warm_receipts(out, arm, update, parent)}


def verify_phase(out, arm, endpoint, release, parent_archive):
    """Read from SCRATCH or its archive after a successful continuation."""
    out = Path(out)
    parent, metrics_pin = _phase_inputs(out, arm, endpoint, release, parent_archive)
    start = PARENTS[endpoint]
    config = _output_recipe(out, arm, endpoint)
    summary = _read(out / "summary.json")
    warm = {"policy": POLICY, "checkpoint_step": start, "applied_before_update": start + 1}
    _require_fields(summary, {"stopped": "max_steps", "steps": endpoint, "world_size": 4, "workers_per_rank": 6,
                              "batch_per_process": 8, "prefetch": True, "accum_steps": 1, "micro_batch": 8,
                              "pose_stats_sha256": release["inputs"]["pose_stats"],
                              "contrastive_resume_warmup": warm}, "summary")
    current = summary["contrastive"]
    provenance = {name: release[name] for name in ("source_sha256", "calibration_sha256", "cohort_sha256")}
    provenance["input_sha256"] = release["inputs"]
    _require_fields(current, {"config": config["contrastive"], "optimizer_updates": endpoint,
                              "queue_last_step": endpoint - 1, "initial_sha256": parent["initial_sha256"],
                              "provenance": provenance}, "contrastive summary")
    return {"status": "PASSED", "arm": arm, "endpoint": endpoint,
            "profiles": _profiles(out, endpoint, release, config),
            "O-A": verify_layout(out, arm, endpoint, benchmark_dir=BENCHMARK / arm),
            "O-C": _warm_receipts(out, arm, start + 1, parent),
            "coverage": _coverage(current, parent, endpoint),
            "metrics": _metrics(out / "metrics.jsonl", start, config_from_dict(config), metrics_pin)}
