"""Postconditions of the six production allocations, checked on already written outputs."""
import hashlib
import json
import math
import re
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "results/infra/contrastive_targets_20261118"
PROPOSAL = AREA / "training_proposal_20261202"
BENCHMARK = AREA / "benchmark_execution_20261121"
FIELDS = ("grad_norm", "grad_clip_factor", "contrast_projector_grad_norm",
          "contrast_global_grad_base", "contrast_global_grad_nce", "contrast_global_grad_rnc",
          "contrast_global_cos_nce_base", "contrast_global_cos_rnc_base",
          "shared_grad_pose", "shared_grad_anchors", "shared_grad_cos")
BOUNDARY = {"student", "teacher", "optimizer", "contrastive_state", "prepared_runtime_sha256",
            "student_buffers_sha256", "teacher_buffers_sha256", "anchor_targets_sha256",
            "python_rng", "numpy_rng", "rng_torch_cpu", "rng_torch_device", "input_sha256", "grad_none"}
POLICY = "neutral_backward_v1"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix_gradients(current, reference, expected_hash):
    if digest(reference) != expected_hash:
        raise ValueError("O-B: historical benchmark metrics hash differs")
    counts = dict.fromkeys(FIELDS, 0)
    with current.open() as actual, reference.open() as historical:
        for step in range(1, 577):
            lines = (historical.readline(), actual.readline())
            if not all(lines):
                raise ValueError(f"O-B: missing update {step}")
            old, new = map(json.loads, lines)
            if any(type(row.get("step")) is not int or row["step"] != step for row in (old, new)):
                raise ValueError(f"O-B: expected update {step}")
            for name in FIELDS:
                if (name in old) != (name in new):
                    raise ValueError(f"O-B: update {step} missing or extra field {name}")
                if name in old:
                    values = old[name], new[name]
                    if any(type(v) is not float or not math.isfinite(v) for v in values):
                        raise ValueError(f"O-B: update {step} invalid {name}")
                    if struct.pack("!d", values[0]) != struct.pack("!d", values[1]):
                        raise ValueError(f"O-B: update {step} {name}: historical {values[0]!r}, observed {values[1]!r}")
                    counts[name] += 1
        if historical.readline():
            raise ValueError("O-B: historic file extends beyond 576")
    return {"steps": [1, 576], "fields_compared": counts, "values_compared": sum(counts.values()),
            "historical_metrics_sha256": expected_hash}


def warm_receipts(out, arm):
    files = [out / f"ddp_resume_warmup.step0005001.rank{r}.json" for r in range(4)]
    if set(out.glob("ddp_resume_warmup.*.json")) != set(files):
        raise ValueError("O-C: expected exactly four warm-up receipts at update 5001")
    for rank, path in enumerate(files):
        receipt = read(path)
        expected = {"schema": POLICY, "arm": arm, "rank": rank, "world_size": 4, "update": 5001, "failure": None}
        if any(k not in receipt or type(receipt[k]) is not type(v) or receipt[k] != v for k, v in expected.items()):
            raise ValueError(f"O-C: mismatched warm-up receipt for rank {rank}")
        if any(k not in receipt or receipt[k] is not None for k in ("backward_failure", "boundary_failure")):
            raise ValueError(f"O-C: warm-up failure on rank {rank}")
        before = receipt.get("before")
        if (not isinstance(before, dict) or set(before) != BOUNDARY or before["grad_none"] is not True
                or before != receipt.get("after")
                or any(not isinstance(before[k], str) or not re.fullmatch(r"[a-f0-9]{64}", before[k])
                       for k in BOUNDARY - {"grad_none"})):
            raise ValueError(f"O-C: scientific boundary differs or is incomplete on rank {rank}")
    return {p.name: digest(p) for p in files}


def verify_phase(out, arm, endpoint):
    from contrastive_prepare import source_digest
    return verify_recorded_phase(out, arm, endpoint, source_digest())


def verify_recorded_phase(out, arm, endpoint, source):
    """Replay a recorded receipt against its original authenticated source."""
    from contrastive_numeric_profile import assert_numeric_flags
    from wearusfm.training.ddp_layout import verify_layout

    out = Path(out)
    if arm not in ("C0", "CN", "CR") or endpoint not in (5000, 19618):
        raise ValueError("unknown training cell")
    config = read(out / "config.json")
    # Compare canonical content as the trainer serializes with different whitespace.
    original = read(BENCHMARK / arm / "config.json")
    original["max_steps"] = endpoint
    original["schedule"]["keep_checkpoints"] = [5000, 19618]
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if canonical != json.dumps(original, sort_keys=True, separators=(",", ":"), allow_nan=False):
        raise ValueError("training output recipe differs from the planned arm and dose")
    canonical_sha = hashlib.sha256(canonical.encode()).hexdigest()
    initial = endpoint == 5000
    phase = "initial" if initial else "resume"
    expected = {"policy": POLICY, "checkpoint_step": None if initial else 5000,
                "applied_before_update": None if initial else 5001}
    summary = read(out / "summary.json")
    if (summary.get("stopped") != "max_steps" or summary.get("steps") != endpoint
            or summary.get("world_size") != 4 or summary.get("workers_per_rank") != 6
            or summary.get("batch_per_process") != 8 or summary.get("contrastive_resume_warmup") != expected
            or summary.get("contrastive", {}).get("config") != config["contrastive"]
            or summary["contrastive"].get("optimizer_updates") != endpoint
            or summary["contrastive"].get("provenance", {}).get("source_sha256") != source):
        raise ValueError(f"{phase}: incomplete or mismatched summary/neutral backward")
    result = {"status": "PASSED", "arm": arm, "endpoint": endpoint, "profiles": {}}
    config_pin = read(PROPOSAL / "plan.json")["config_sha256"][f"{arm}.{endpoint}.config.json"]
    prefix = "numeric_profile" if initial else "numeric_profile.resume19618"
    for rank in range(4):
        path = out / f"{prefix}.rank{rank}.json"
        profile = read(path)
        if (type(profile.get("rank")) is not int or profile["rank"] != rank or profile.get("world_size") != 4
                or profile.get("source_sha256") != source or profile.get("phase") != phase or profile.get("config_sha256") != config_pin
                or profile.get("config_canonical_sha256") != canonical_sha):
            raise ValueError(f"{phase}: wrong numeric receipt for rank {rank}")
        assert_numeric_flags(profile["flags"])
        result["profiles"][path.name] = digest(path)
    result["O-A"] = verify_layout(out, arm, endpoint, benchmark_dir=BENCHMARK / arm)
    if initial:
        if any(out.glob("ddp_resume_warmup.*.json")):
            raise ValueError("unexpected restart receipt in first phase")
        pin = read(PROPOSAL / "estimate.json")["arms"][arm]["metrics_sha256"]
        result["O-B"] = prefix_gradients(out / "metrics.jsonl", BENCHMARK / arm / "metrics.jsonl", pin)
        if arm == "C0":
            result["O-B"]["C0_after_observer"] = {
                "historical_observer_updates": [128, 256], "production_observer_enabled": False,
                "matched_updates_after_first_observation": [129, 576],
                "interpretation": "No difference detected in the recorded gradient fields on these updates."}
    else:
        result["O-C"] = warm_receipts(out, arm)
    return result
