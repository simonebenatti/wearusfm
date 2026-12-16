"""Read the actual benchmark format and exercise both extension boundaries."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

from test_contrastive_training_layout import _receipts

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from contrastive_numeric_profile import NumericProfileUnavailable
from release import contrastive_extension_readout as reader


def _write(path, data):
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("arm", ["C0", "CN", "CR"])
def test_metric_contract_accepts_actual_archived_trainer_rows(arm):
    path = reader.BENCHMARK / arm / "metrics.jsonl"
    cfg = reader.config_from_dict(reader._read(path.parent / "config.json"))
    with path.open("rb") as stream:
        prefix = b"".join(stream.readline() for _ in range(544))
    pin = {"bytes": len(prefix), "sha256": hashlib.sha256(prefix).hexdigest()}
    checks = reader._metrics(path, 544, cfg, pin)
    assert checks["steps"] == [545, 576]
    assert checks["sha256"] == reader.digest(path)


def _records(path, cfg, start):
    """Emit the real number of updates with a compact batch-origin fixture."""
    objective = reader.ContrastiveConfig(**cfg.contrastive)
    prefix = hashlib.sha256()
    with path.open("wb") as stream:
        for step in range(1, cfg.max_steps + 1):
            wn, wr = objective.weights(step - 1)
            lr = 1e-4 * min(1., step / 1962)
            if step > 39237:
                lr *= 1. - (step - 39238) / 9809
            row = {"step": step, "windows": 32, "contrast_windows": 32., "origin": [0] * 32,
                   "contrastive_calibration_only": False, "lr": lr, "grad_norm": 2., "grad_clip_factor": .5,
                   "contrast_nce_weight": wn, "contrast_rnc_weight": wr, "contrast_projector_grad_norm": .1,
                   "total": 2., "pose": 1., "contrast_nce": 2., "contrast_rnc": 3.}
            if objective.wants_gradients(step - 1):
                row.update(dict.fromkeys(reader.GLOBAL_GRADIENTS, 1.))
            if step % 500 == 0:
                row.update(dict.fromkeys(reader.POSE_GRADIENTS, 1.))
            line = (json.dumps(row) + "\n").encode()
            stream.write(line)
            if step <= start:
                prefix.update(line)
            if step == start:
                length = stream.tell()
    return {"bytes": length, "sha256": prefix.hexdigest()}


def _phase(out, arm, endpoint, *, with_metrics=False):
    previous = reader.PARENTS[endpoint]
    archive = out / "parent"
    archive.mkdir()
    config = reader.recipe(arm, endpoint)
    _write(out / "config.json", config)
    config_pin = reader.recipe_hashes()[f"{arm}.{endpoint}.config.json"]
    blocks, partial = divmod(endpoint - 256, 1024)
    completed = [{"updates": 1024, "through_step": 255 + 1024 * i, "passed": True} for i in range(1, blocks + 1)]
    parent = {"config": config["contrastive"], "initial_sha256": "1" * 64, "final_student_sha256": "2" * 64,
              "final_teacher_sha256": "3" * 64, "coverage_completed_blocks": completed[:(previous - 256) // 1024]}
    _write(archive / "summary.json", {"steps": previous, "stopped": "max_steps", "world_size": 4,
                                      "contrastive": parent})
    prior_metrics = _records(out / "metrics.jsonl", reader.config_from_dict(config), previous) if with_metrics else {}
    summary_pin = reader.digest(archive / "summary.json")
    _write(archive / "phase_receipt.json",
           {"arm": arm, "cell": f"{arm}-{previous}", "status": "PASSED", "errors": [], "endpoint": previous,
            "files": {"checkpoint.pt": {"sha256": "4" * 64}, "summary.json": {"sha256": summary_pin},
                      "metrics.jsonl": prior_metrics}})
    provenance = {"source_sha256": reader.source_digest(), "cohort_sha256": "a" * 64, "calibration_sha256": "b" * 64}
    inputs = {"pose_stats": "c" * 64}
    release = {**provenance, "arm": arm, "endpoint": endpoint, "phase": "resume", "ddp_resume_policy": reader.POLICY,
               "inputs": inputs, "config_sha256": config_pin, "resume_checkpoint_sha256": "4" * 64,
               "resume_summary_sha256": summary_pin}
    current = {"config": config["contrastive"], "optimizer_updates": endpoint, "queue_last_step": endpoint - 1,
               "initial_sha256": parent["initial_sha256"], "provenance": {**provenance, "input_sha256": inputs},
               "coverage_completed_blocks": completed, "coverage_failed_block": None,
               "coverage_partial_block": {"updates": partial, "through_step": endpoint - 1, "passed": False}}
    summary = {"steps": endpoint, "world_size": 4, "workers_per_rank": 6, "batch_per_process": 8, "prefetch": True,
               "stopped": "max_steps", "pose_stats_sha256": inputs["pose_stats"], "accum_steps": 1, "micro_batch": 8,
               "contrastive_resume_warmup": {"checkpoint_step": previous, "applied_before_update": previous + 1,
                                             "policy": reader.POLICY}, "contrastive": current}
    _write(out / "summary.json", summary)
    _receipts(out, arm)
    for rank in range(4):
        profile = reader._read(reader.BENCHMARK / arm / f"numeric_profile.rank{rank}.json")
        profile.update(config_sha256=config_pin, source_sha256=release["source_sha256"], phase="resume",
                       config_canonical_sha256=hashlib.sha256(reader._canonical(config).encode()).hexdigest())
        _write(out / f"numeric_profile.resume{endpoint}.rank{rank}.json", profile)
        layout = reader._read(out / f"ddp_layout.step0005001.rank{rank}.json")
        for update in (19619, 39237, 39238, 49046):
            if update <= endpoint:
                _write(out / f"ddp_layout.step{update:07d}.rank{rank}.json", {**layout, "update": update})
        boundary = {**dict.fromkeys(reader.BOUNDARY, "f" * 64), "grad_none": True,
                    "student": parent["final_student_sha256"], "teacher": parent["final_teacher_sha256"]}
        for update in (5001, 19619, 39238):
            if update <= endpoint:
                _write(out / f"ddp_resume_warmup.step{update:07d}.rank{rank}.json",
                       {"schema": reader.POLICY, "rank": rank, "arm": arm, "update": update, "world_size": 4,
                        "failure": None, "backward_failure": None, "boundary_failure": None,
                        "before": boundary, "after": boundary})
    return release, archive


@pytest.mark.parametrize("arm,endpoint", [("CN", 39237), ("CR", 49046)])
def test_extension_postconditions_full_dose(tmp_path, arm, endpoint):
    release, parent = _phase(tmp_path, arm, endpoint, with_metrics=True)
    result = reader.verify_phase(tmp_path, arm, endpoint, release, parent)
    assert result["O-A"]["updates"] == [n for n in (5000, 5001, 19619, 39237, 39238, 49046) if n <= endpoint]
    assert result["O-A"]["parameters"] == 270
    assert len(result["O-C"]) == len(result["profiles"]) == 4
    metrics = result["metrics"]
    assert metrics["first_lr"] == 1e-4
    assert metrics["last_lr"] == pytest.approx(1e-4 if endpoint == 39237 else 1e-4 / 9809)
    assert metrics["updates"] == endpoint - reader.PARENTS[endpoint]
    assert result["status"] == "PASSED"


@pytest.mark.parametrize("file,keys,value,error", [
    ("summary.json", ["steps"], 49045, "summary: wrong or missing steps"),
    ("summary.json", ["contrastive_resume_warmup", "applied_before_update"], 39237, "contrastive_resume_warmup"),
    ("summary.json", ["contrastive", "queue_last_step"], 49046, "queue_last_step"),
    ("summary.json", ["contrastive", "optimizer_updates"], 9809, "optimizer_updates"),
    ("summary.json", ["contrastive", "coverage_partial_block", "updates"], 0, "partial coverage block"),
    ("summary.json", ["contrastive", "coverage_completed_blocks", -1, "passed"], False, "coverage block"),
    ("summary.json", ["contrastive", "coverage_failed_block"], {}, "coverage failure"),
    ("config.json", ["schedule", "total_steps"], 49045, "output recipe"),
    ("parent/summary.json", ["steps"], 39236, "previous summary changed"),
    ("parent/phase_receipt.json", ["status"], "FAILED_REQUIRES_REVIEW", "previous phase"),
    ("numeric_profile.resume49046.rank2.json", ["flags", "matmul_tf32"], True, "numeric profile differs"),
    ("numeric_profile.resume49046.rank2.json", ["config_sha256"], "c" * 64, "config_sha256"),
    ("ddp_resume_warmup.step0039238.rank3.json", ["after", "optimizer"], "d" * 64, "non-neutral warm-up"),
    ("ddp_resume_warmup.step0039238.rank3.json", ["after", "grad_none"], 1, "non-neutral warm-up"),
    ("ddp_resume_warmup.step0039238.rank3.json", ["boundary_failure"], "problem", "boundary_failure"),
    ("ddp_resume_warmup.step0039238.rank3.json", ["rank"], 2, "wrong or missing rank"),
])
def test_bad_phase_cannot_pass(tmp_path, file, keys, value, error):
    release, parent = _phase(tmp_path, "C0", 49046)
    path = tmp_path / file
    record = reader._read(path)
    section = record
    for name in keys[:-1]:
        section = section[name]
    section[keys[-1]] = value
    _write(path, record)
    with pytest.raises((ValueError, NumericProfileUnavailable), match=error):
        reader.verify_phase(tmp_path, "C0", 49046, release, parent)


@pytest.mark.parametrize("model", ["student", "teacher"])
def test_neutrality_must_start_at_previous_weights(tmp_path, model):
    release, parent = _phase(tmp_path, "CN", 39237)
    path = tmp_path / "ddp_resume_warmup.step0019619.rank1.json"
    rec = reader._read(path)
    rec["before"][model] = rec["after"][model] = "d" * 64
    _write(path, rec)
    with pytest.raises(ValueError, match=f"{model} at restart"):
        reader.verify_phase(tmp_path, "CN", 39237, release, parent)


@pytest.mark.parametrize("problem,reason", [
    ("lr", "WSD learning rate"), ("step", "training record"), ("total", "nonfinite"), ("extra", "extend beyond"),
    ("prefix", "immutable parent prefix"), ("truncated", "truncated metrics"), ("contrast_nce_weight", "weights"),
    ("grad_clip_factor", "clipping"), ("contrast_global_grad_base", "invalid contrast_global_grad_base"),
])
def test_metrics_fail_closed(tmp_path, problem, reason):
    source = reader.BENCHMARK / "CN"
    cfg = reader.config_from_dict(reader._read(source / "config.json"))
    rows = (source / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    prefix = b"".join(rows[:544])
    pin = {"bytes": len(prefix), "sha256": hashlib.sha256(prefix).hexdigest()}
    if problem == "extra":
        rows.append(rows[-1])
    elif problem == "prefix":
        rows[0] = b" " + rows[0]
    elif problem == "truncated":
        rows.pop()
    else:
        row = json.loads(rows[-1])
        row[problem] = {"total": float("nan"), "contrast_global_grad_base": None}.get(problem, 0)
        rows[-1] = json.dumps(row).encode() + b"\n"
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b"".join(rows))
    with pytest.raises(ValueError, match=reason):
        reader._metrics(path, 544, cfg, pin)


def _live_phase(out, endpoint):
    release, parent = _phase(out, "C0", endpoint)
    start = reader.PARENTS[endpoint]
    # The first-update check authenticates the previous bytes, independently of
    # the complete metrics audit performed on closing the phase.
    prefix = b"{}\n" * start
    receipt = reader._read(parent / "phase_receipt.json")
    receipt["files"]["metrics.jsonl"] = {"bytes": len(prefix), "sha256": hashlib.sha256(prefix).hexdigest()}
    _write(parent / "phase_receipt.json", receipt)
    row = {"step": start + 1, "windows": 32, "contrast_windows": 32, "origin": [0] * 32,
           "contrastive_calibration_only": False, "lr": 1e-4, "total": 3., "pose": 2., "grad_norm": 1.,
           "grad_clip_factor": 1., "contrast_nce_weight": 0., "contrast_rnc_weight": 0.,
           "contrast_projector_grad_norm": 0., "contrast_nce": 2., "contrast_rnc": 3.}
    (out / "summary.json").unlink()
    for path in out.glob(f"ddp_layout.step{endpoint:07d}.*.json"):
        path.unlink()
    return release, parent, prefix, row


@pytest.mark.parametrize("endpoint", [39237, 49046])
def test_first_update_requires_complete_line_and_no_end_of_phase_files(tmp_path, endpoint):
    release, parent, prefix, row = _live_phase(tmp_path, endpoint)
    encoded = json.dumps(row).encode()
    for tail in (b"", encoded[:40], encoded):
        (tmp_path / "metrics.jsonl").write_bytes(prefix + tail)
        result = reader.verify_first_update(tmp_path, "C0", endpoint, release, parent)
        assert result["status"] == "WAITING_FIRST_UPDATE"
    (tmp_path / "metrics.jsonl").write_bytes(prefix + encoded + b"\n{")
    result = reader.verify_first_update(tmp_path, "C0", endpoint, release, parent)
    assert result["status"] == "FIRST_UPDATE_VERIFIED"
    assert result["O-A"]["updates"][-1] == row["step"] == result["update"]
    assert len(result["O-C"]) == 4


@pytest.mark.parametrize("problem,reason", [
    ("short", "truncated parent prefix"), ("changed", "immutable parent prefix"), ("step", "training record"),
    ("null", "first update is not a training record"), ("warmup", "exactly four warm-up"), ("profile", "four numeric"),
    ("extra_warmup", "four warm-up receipts per restart"),
    ("ddp", "first DDP layout differs"), ("stop", "STOP marker"),
])
def test_live_reader_distinguishes_errors_from_incomplete_append(tmp_path, problem, reason):
    release, parent, prefix, row = _live_phase(tmp_path, 39237)
    if problem == "short":
        prefix = prefix[:-1]
    elif problem == "changed":
        prefix = b"()" + prefix[2:]
    elif problem == "null":
        row = None
    elif problem == "step":
        row["step"] += 1
    elif problem == "warmup":
        (tmp_path / "ddp_resume_warmup.step0019619.rank1.json").unlink()
    elif problem == "extra_warmup":
        _write(tmp_path / "ddp_resume_warmup.step0019620.rank1.json", {})
    elif problem == "profile":
        (tmp_path / "numeric_profile.resume39237.rank2.json").unlink()
    elif problem == "ddp":
        path = tmp_path / "ddp_layout.step0019619.rank2.json"
        data = reader._read(path)
        data["layout"][0]["members"][0]["name"] += "_altered"
        data["layout_sha256"] = hashlib.sha256(reader._canonical(data["layout"]).encode()).hexdigest()
        _write(path, data)
    elif problem == "stop":
        (tmp_path / "STOP").write_text("failure")
    tail = b"" if problem == "short" else json.dumps(row).encode() + b"\n"
    (tmp_path / "metrics.jsonl").write_bytes(prefix + tail)
    with pytest.raises(ValueError, match=reason):
        reader.verify_first_update(tmp_path, "C0", 39237, release, parent)
