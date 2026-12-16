"""Both WSD continuations use each arm's own frozen calibration and parent."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import contrastive_run as runner
from release import contrastive_extension_recipe as extension
from release import contrastive_long_evidence as historical
from wearusfm.training.contrastive_objectives import ContrastiveConfig
from wearusfm.training.pairing import state_sha256


CALIBRATION_DIR = historical.CALIBRATION.parent / "calibration"
ARMS = ("C0", "CN", "CR")


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("step", [39237, 49046])
def test_only_dose_changes_from_signed_parent(arm, step):
    original = historical.checked_recipes()[1][f"{arm}.19618.config.json"]
    original["max_steps"] = step
    payload = (json.dumps(original, indent=2, allow_nan=False) + "\n").encode()
    assert extension.recipe_bytes(arm, step) == payload
    assert extension.recipe_hashes()[f"{arm}.{step}.config.json"] == historical.digest(payload)
    receipt = runner._read(historical.CALIBRATION)
    cfg = runner.validate_recipe(original, "training", receipt, CALIBRATION_DIR)
    assert cfg.max_steps == step
    assert (cfg.schedule.decay_start, cfg.schedule.total_steps) == (39237, 49046)
    assert cfg.schedule.keep_checkpoints == (5000, 19618)
    assert cfg.warmup_steps == 1962
    assert runner.numeric_profile_path(ROOT, "training", "resume", 2, step).name == (
        f"numeric_profile.resume{step}.rank2.json")
    with pytest.raises(ValueError, match="technical benchmark"):
        runner.validate_recipe(original, "benchmark", receipt, CALIBRATION_DIR)


@pytest.mark.parametrize("key, value", [
    ("nce_weight", .1), ("rnc_weight", .1), ("seed", 3), ("max_steps", 39238),
    ("max_steps", 39237.0), ("decay_fraction", .15), ("total_steps", 49045),
    ("keep_checkpoints", [5000, 19618, 39237]), ("warmup_steps", 1000),
    ("ms_fast_window_ms", 50.), ("rms_window_ms", 25.), ("jepa_weight", 1.),
])
def test_refuse_new_objective_schedule_stream_or_dose(key, value):
    raw = extension.recipe("CN", 39237)
    group = next(d for d in [raw, raw["schedule"], raw["contrastive"], raw["loader"], raw["jepa"]] if key in d)
    group[key] = value
    with pytest.raises(ValueError):
        runner.validate_recipe(raw, "training", runner._read(historical.CALIBRATION), CALIBRATION_DIR)


def test_refuse_unrelated_calibration_and_wrong_root_priority():
    receipt = runner._read(historical.CALIBRATION)
    receipt["weights"]["rnc"] = .4
    with pytest.raises(ValueError, match="unrecognized calibration"):
        runner.validate_recipe(extension.recipe("CR", 49046), "training", receipt, CALIBRATION_DIR)
    roots = runner._read(historical.BASE / "releases/benchmark_20261121/benchmark_CR.job.json")["roots"]
    extension.validate_roots("CR", list(map(Path, roots)))
    with pytest.raises(ValueError, match="priority"):
        extension.validate_roots("CR", list(map(Path, reversed(roots))))


def make_parent(arm, step):
    parent = {39237: 19618, 49046: 39237}[step]
    previous = {19618: 5000, 39237: 19618}[parent]
    source = runner.source_digest()
    origin = historical.sources.RELEASE_SOURCE if parent == 19618 else source
    cfg = {**extension.recipe(arm, step), "max_steps": parent}
    policy = runner.RESUME_POLICY
    cohort = runner._read(historical.COHORT)
    inputs = runner._read(historical.CALIBRATION)["input_sha256"]
    release = {"campaign": extension.CAMPAIGN, "stage": "training", "arm": arm, "phase": "resume",
               "ddp_resume_policy": policy, "endpoint": step, "source_sha256": source, "inputs": inputs,
               "cohort_sha256": historical.COHORT_SHA, "calibration_sha256": historical.CALIBRATION_SHA}
    provenance = {"source_sha256": origin, "input_sha256": inputs, "cohort_sha256": historical.COHORT_SHA,
                  "calibration_sha256": historical.CALIBRATION_SHA}
    blocks, partial = divmod(parent - 256, 1024)
    state = {"step": parent, "world_size": 4, "config": cfg, "ddp_resume_policy": policy,
             "stream": {"num_workers": 6, "segment": 1200, "world_size": 4},
             "rank_rng": [{"torch_rng": torch.get_rng_state(), "cuda_rng": torch.arange(5, dtype=torch.uint8)}
                          for _ in range(4)],
             "contrastive_initial_sha256": cohort["initial_state_sha256"], "contrastive_provenance": provenance,
             "pose_stats_sha256": inputs["pose_stats"], "data_signature": {"manifest": inputs["manifest"]},
             "student": {"weight": torch.arange(4)}, "teacher": {"weight": torch.ones(3)},
             "optimizer": {"state": {0: {"step": parent}}, "param_groups": [{"params": [0]}]},
             "contrastive_state": {"schema": 1, "config": asdict(ContrastiveConfig(**cfg["contrastive"])),
                                   "expected_datasets": ["emg2pose"], "queue": {"last_step": parent - 1},
                                   "coverage": {"updates": partial},
                                   "coverage_reports": [{"passed": True} for _ in range(blocks)]}}
    summary = {"steps": parent, "stopped": "max_steps", "pose_stats_sha256": inputs["pose_stats"],
               "world_size": 4, "workers_per_rank": 6, "batch_per_process": 8,
               "contrastive_resume_warmup": {"policy": policy, "checkpoint_step": previous,
                                             "applied_before_update": previous + 1},
               "contrastive": {"initial_sha256": cohort["initial_state_sha256"], "provenance": dict(provenance),
                               "config": dict(cfg["contrastive"]), "optimizer_updates": parent,
                               "queue_last_step": parent - 1, "expected_datasets": ["emg2pose"],
                               "final_student_sha256": state_sha256(state["student"]),
                               "final_teacher_sha256": state_sha256(state["teacher"]),
                               "coverage_completed_blocks": [{"passed": True} for _ in range(blocks)],
                               "coverage_partial_block": {"updates": partial}, "coverage_failed_block": None}}
    return release, cohort, state, summary


def write_parent(out, release, state, summary):
    path = out / "checkpoint.pt"
    torch.save(state, path)
    release["resume_checkpoint_sha256"] = runner.sha(path)
    path = out / "summary.json"
    path.write_text(json.dumps(summary))
    release["resume_summary_sha256"] = runner.sha(path)


@pytest.mark.parametrize("step", [39237, 49046])
@pytest.mark.parametrize("arm", ARMS)
def test_parent_and_summary_survive_real_mmap_validation(tmp_path, arm, step):
    release, cohort, state, summary = make_parent(arm, step)
    write_parent(tmp_path, release, state, summary)
    runner.validate_resume(release, tmp_path, cohort)
    for pin in ("resume_checkpoint_sha256", "resume_summary_sha256"):
        with pytest.raises(ValueError, match="pins differ"):
            runner.validate_resume({**release, pin: "0" * 64}, tmp_path, cohort)


@pytest.mark.parametrize("step", [39237, 49046])
@pytest.mark.parametrize("change", ["warmup", "source", "policy", "stream", "teacher", "student", "adam",
                                     "rank_cuda", "rank_cpu", "dose", "queue", "coverage", "lambda", "stop"])
def test_even_repinned_wrong_parent_is_refused(tmp_path, change, step):
    release, cohort, state, summary = make_parent("CN", step)
    if change == "warmup":
        summary["contrastive_resume_warmup"]["applied_before_update"] += 1
    elif change == "source":
        source = historical.sources.RELEASE_SOURCE if step == 49046 else release["source_sha256"]
        state["contrastive_provenance"]["source_sha256"] = source
        summary["contrastive"]["provenance"]["source_sha256"] = source
    elif change == "policy":
        state.pop("ddp_resume_policy")
    elif change == "stream":
        state["stream"]["num_workers"] = 1
    elif change in ("teacher", "student"):
        state[change]["weight"][0] += 1
    elif change == "adam":
        state["optimizer"]["state"].clear()
    elif change in ("rank_cpu", "rank_cuda"):
        key = "cuda_rng" if change == "rank_cuda" else "torch_rng"
        del state["rank_rng"][3][key]
    elif change == "dose":
        state["step"] = summary["steps"] = 5000
    elif change == "queue":
        state["contrastive_state"]["queue"]["last_step"] -= 1
    elif change == "coverage":
        state["contrastive_state"]["coverage"]["updates"] = 0
    elif change == "lambda":
        state["contrastive_state"]["config"]["nce_weight"] = .1
    elif change == "stop":
        (tmp_path / "STOP").write_text("interrupted")
    write_parent(tmp_path, release, state, summary)
    with pytest.raises(ValueError):
        runner.validate_resume(release, tmp_path, cohort)


def test_release_dispatch_checks_original_evidence_and_new_budget(tmp_path, monkeypatch):
    from types import SimpleNamespace

    release, cohort, _, _ = make_parent("CR", 49046)
    cfg = tmp_path / "CR.49046.config.json"
    cfg.write_bytes(extension.recipe_bytes("CR", 49046))
    audit = tmp_path / "audit.json"
    audit.write_bytes(gzip.decompress((historical.ACCOUNTING.parent / "audit.json.gz").read_bytes()))
    release.update(status="APPROVED_FOR_TRAINING", review_pin="c" * 40, config_sha256=runner.sha(cfg),
                   audit_sha256=runner.sha(audit), audit_sacct=historical.pin(historical.ACCOUNTING),
                   world_size=4, workers_per_rank=6)
    # Only the operator's future binding and physical files on Leonardo are
    # stand-ins. Use the actual historical calibration, audit and benchmarks.
    budget = tmp_path / "new_budget.json"
    calls = []

    def authorize(actual, budget_path, seconds):
        calls.append((actual["endpoint"], budget_path, seconds))
        if budget_path != budget or seconds != 123:
            raise ValueError("unapproved budget")

    stub = SimpleNamespace(verify_sources=runner.source_digest, validate_extension_release=authorize)
    monkeypatch.setitem(sys.modules, "release.contrastive_extension_jobs", stub)
    files = {name: tmp_path / name for name in release["inputs"]}
    on_cluster = {path: release["inputs"][name] for name, path in files.items()}
    sha = runner.sha
    monkeypatch.setattr(runner, "sha", lambda path: on_cluster[path] if path in on_cluster else sha(path))
    benchmark = historical.BASE / "benchmark_execution_20261121"
    paths = {arm: benchmark / arm / "summary.json" for arm in ARMS}
    args = {"config_path": cfg, "input_paths": files, "calibration_path": historical.CALIBRATION,
            "calibration_run_dir": CALIBRATION_DIR, "cohort_path": historical.COHORT,
            "benchmark_paths": paths, "audit_path": audit, "time_limit_s": 123, "budget_path": budget}
    assert runner.validate_release(release, "training", **args) == cohort
    assert calls == [(49046, budget, 123)]
    for key, value in [("phase", "initial"), ("arm", "CN"), ("endpoint", 39237),
                       ("calibration_sha256", "d" * 64), ("cohort_sha256", "c" * 64),
                       ("audit_sacct", {}), ("source_sha256", "0" * 64)]:
        with pytest.raises(ValueError):
            runner.validate_release({**release, key: value}, "training", **args)
    with pytest.raises(ValueError, match="unapproved budget"):
        runner.validate_release(release, "training", **{**args, "budget_path": historical.BUDGET})
    with pytest.raises(ValueError, match="benchmark"):
        runner.validate_release(release, "training", **{**args, "benchmark_paths": {}})
    stub.verify_sources = lambda: historical.sources.RELEASE_SOURCE
    with pytest.raises(ValueError, match="inventory"):
        runner.validate_release(release, "training", **args)


@pytest.mark.parametrize("step", [39237, 49046])
def test_runner_explicitly_sets_parent_digest_and_preserves_input_order(tmp_path, monkeypatch, step):
    from contextlib import nullcontext
    import contrastive_numeric_profile as profile

    release, cohort, state, summary = make_parent("C0", step)
    out = tmp_path / "out"
    out.mkdir()
    write_parent(out, release, state, summary)
    release_path = tmp_path / "release.json"
    release_path.write_text(json.dumps(release))
    config = tmp_path / "config.json"
    config.write_bytes(extension.recipe_bytes("C0", step))
    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"scales": {}, "window_s": {}}')
    argv = ["contrastive_run", "--stage", "training", "--config", str(config),
            "--release", str(release_path), "--calibration-report", str(historical.CALIBRATION),
            "--calibration-run-dir", str(CALIBRATION_DIR), "--manifest", str(inputs), "--scales", str(inputs),
            "--window-seconds", str(inputs), "--out-dir", str(out), "--time-limit-s", "123", "--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(runner, "validate_release", lambda *a, **k: cohort)
    monkeypatch.setattr(runner.R, "check_input_files", lambda *a: None)
    with pytest.raises(ValueError, match="priority"):
        runner.main()
    monkeypatch.setattr(extension, "validate_roots", lambda *a: None)
    monkeypatch.setattr(runner.R, "dist_from_env", lambda: runner.R.DistContext(0, 4, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda _: None)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(profile, "numeric_profile", lambda **k: nullcontext({}))
    seen = []

    def record_training(cfg, *args, **kwargs):
        seen.append(kwargs)
        return {"stopped": "max_steps", "steps": cfg.max_steps}

    monkeypatch.setattr(runner.R, "train", record_training)
    runner.main()
    assert len(seen) == 1
    assert seen[0]["contrastive_resume_warmup"] is True
    assert seen[0]["contrastive_resume_source_sha256"] == state["contrastive_provenance"]["source_sha256"]
    assert seen[0]["contrastive_provenance"]["source_sha256"] == release["source_sha256"]
    assert (out / f"numeric_profile.resume{step}.rank0.json").is_file()
