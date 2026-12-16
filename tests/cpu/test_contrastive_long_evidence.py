"""One historical exception, exercised with the real frozen inputs and scientific gates."""
import copy
import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import contrastive_run as runner
from release import contrastive_long_binding as binding
from release import contrastive_long_evidence as E


def historical():
    return (E.checked_json(E.HISTORICAL, E.READOUT_SHA, gzip_sha=E.READOUT_GZIP_SHA),
            E.checked_json(E.DIAGNOSTIC, E.DIAGNOSTIC_SHA, gzip_sha=E.DIAGNOSTIC_GZIP_SHA))


def test_single_explained_finding_and_diagnostic():
    E.check_explained_finding(*historical())


@pytest.mark.parametrize("case", ["missing_moment", "extra_moment", "queue", "extra_failure", "inconclusive",
                                  "wrong_fork", "wrong_continuous", "warm_payload", "parity", "profile",
                                  "replicas_state", "replicas_checkpoint", "CR", "input_rng", "model"])
def test_any_wider_historical_exception_is_refused(case):
    r, d = historical()
    a = r["arms"]["CN"]["resume"]["pairs"]
    p = a["continuous__reload_a"]
    if case == "missing_moment":
        p["floating_tensor_relative_to_left"]["optimizer.state.266.exp_avg"] = 0.
    elif case == "extra_moment":
        p["floating_tensor_relative_to_left"]["optimizer.state.265.exp_avg"] = .01001
    elif case == "queue":
        p["failure_reasons"].append("different queue")
    elif case == "extra_failure":
        r["failure_reasons"].append("other")
    elif case == "inconclusive":
        r["inconclusive_reasons"] = ["other arm"]
    elif case == "wrong_fork":
        d["historical"]["fork_sha256"] = "0" * 64
    elif case == "wrong_continuous":
        d["historical"]["reference_endpoint_sha256"]["warm"] = "1" * 64
    elif case == "warm_payload":
        d["endpoint"]["warm"]["exact_scientific_payload"] = False
    elif case == "parity":
        r["zero_weight_parity"]["assessment"]["status"] = "INCONCLUSIVE"
    elif case == "profile":
        r["numeric_context_across_runs"]["status"] = "FAILED"
    elif case == "replicas_state":
        a["reload_a__reload_b"]["floating_tensor_relative_to_left"]["optimizer.state.0.exp_avg"] = 1e-12
    elif case == "replicas_checkpoint":
        a["reload_a__reload_b"]["final_checkpoint_sha256"]["reload_a"] = "a" * 64
    elif case == "CR":
        r["arms"]["CR"]["resume"]["status"] = "FAILED"
    elif case == "input_rng":
        p["input_rng_counter_order_differences"].append("rank_rng")
    elif case == "model":
        p["relative_to_left_displacement_from_initial"]["student"] = .011
    with pytest.raises(ValueError):
        E.check_explained_finding(r, d)


def test_source_inventory_and_declared_delta_are_both_checked(tmp_path, monkeypatch):
    manifest = json.loads(E.sources.MANIFEST.read_bytes())
    original = tmp_path / "source_bridge.json"
    monkeypatch.setattr(E.sources, "MANIFEST", original)
    for section in ("release", "candidate_to_release", "historical_to_release"):
        changed = copy.deepcopy(manifest)
        tree = changed[section]["files"] if section == "release" else changed[section]
        del tree["scripts/contrastive_run.py"]
        original.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="source bridge"):
            E.sources.verify(E.sources.RELEASE_SOURCE)


@pytest.fixture(scope="module")
def deployed_files():
    # The 03/12 gate is tied to its exact checkout. Rebuild only that input
    # from Git and leave its digest, delta and evidence checks in production code.
    files = E.sources.git_files("d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545")
    assert E.sources.inventory(files)["source_sha256"] == E.sources.RELEASE_SOURCE
    return files


@pytest.fixture
def deployed_sources(monkeypatch, deployed_files):
    monkeypatch.setattr(E.sources, "live_files", lambda: deployed_files)
    monkeypatch.setattr(runner, "source_digest", lambda: E.sources.inventory(deployed_files)["source_sha256"])


def test_old_release_rejects_live_extension_sources():
    assert runner.source_digest() != E.sources.RELEASE_SOURCE
    with pytest.raises(ValueError, match="source bridge"):
        E.sources.verify(E.sources.RELEASE_SOURCE)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("signed_long_evidence")
    audit = tmp / "audit.json"
    audit.write_bytes(gzip.decompress((E.ACCOUNTING.parent / "audit.json.gz").read_bytes()))
    cohort, recipes, hashes = E.checked_recipes()
    receipt = E.checked_json(E.CALIBRATION, E.CALIBRATION_SHA)
    estimate = E.checked_json(E.BUDGET, E.BUDGET_SHA)
    configs = {name: tmp / name for name in recipes}
    for name, cfg in recipes.items():
        configs[name].write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")
    return audit, hashes, receipt, estimate, configs


def release_call(bundle, arm, phase):
    audit, hashes, receipt, estimate, configs = bundle
    endpoint = E.PHASES[phase]
    name = f"{arm}.{endpoint}.config.json"
    cap = next(cell["requested_wall_s"] for cell in estimate["arms"][arm]["phases"] if cell["end_step"] == endpoint)
    release = dict(campaign=E.CAMPAIGN, status="APPROVED_FOR_TRAINING", stage="training", arm=arm, phase=phase,
                   ddp_resume_policy="neutral_backward_v1", config_sha256=hashes[name], approved_training_gpu_hours=131,
                   review_pin="b" * 40, source_sha256=E.sources.RELEASE_SOURCE,
                   scientific_decision_pin=E.pin(E.DECISIONS), budget_decision_pin=E.pin(E.BUDGET),
                   inputs=receipt["input_sha256"], measured_budget_sha256=E.BUDGET_SHA, time_limit_s=cap-300,
                   audit_sha256="eb7cbdf49ffdd00148647e82c5f51768edbd17b5ef515d960a1f6edec35754d3",
                   audit_sacct=E.pin(E.ACCOUNTING), calibration_sha256=E.CALIBRATION_SHA, cohort_sha256=E.COHORT_SHA)
    args = dict(config_path=configs[name], input_paths=receipt["input_sha256"], calibration_path=E.CALIBRATION,
                time_limit_s=cap-300, audit_path=audit, cohort_path=E.COHORT,
                calibration_run_dir=E.CALIBRATION.parent / "calibration", budget_path=E.BUDGET,
                benchmark_paths={a: E.BASE / "benchmark_execution_20261121" / a / "summary.json" for a in E.ARMS})
    return release, args


@pytest.mark.parametrize("arm", E.ARMS)
@pytest.mark.parametrize("phase", E.PHASES)
def test_real_six_recipes_and_release_evidence(bundle, deployed_sources, arm, phase, monkeypatch):
    release, args = release_call(bundle, arm, phase)
    monkeypatch.setattr(binding, "require_binding", lambda: {"review_commit": "b" * 40})
    argv = ["contrastive_run", "--recipe-only", "--stage", "training", "--config", str(args["config_path"]),
            "--calibration-report", str(E.CALIBRATION), "--calibration-run-dir", str(args["calibration_run_dir"])]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    assert E.validate_training(release, **args)["source_sha256"] == E.sources.OLD_SOURCE


def test_live_entry_dispatch_uses_pinned_review_and_all_four_scientific_inputs(bundle, deployed_sources, monkeypatch, tmp_path):
    release, args = release_call(bundle, "CN", "resume")
    release.update(world_size=4, workers_per_rank=6)
    monkeypatch.setattr(binding, "require_binding", lambda: {"review_commit": "b" * 40})
    physical = {name: tmp_path / name for name in release["inputs"]}
    args["input_paths"] = physical
    # The full dataset is remote. Stand in only for the four file reads in the
    # common gate; the input tuple itself and all archived evidence remain real.
    remote_pins = {path: release["inputs"][name] for name, path in physical.items()}
    original_sha = runner.sha
    monkeypatch.setattr(runner, "sha", lambda path: remote_pins[path] if path in remote_pins else original_sha(path))
    assert runner.validate_release(release, "training", **args)["calibration_sha256"] == E.CALIBRATION_SHA
    remote_pins[physical["scales"]] = "0" * 64
    with pytest.raises(ValueError, match="data pins differ"):
        runner.validate_release(release, "training", **args)


@pytest.mark.parametrize("bad", ["review", "source", "decision", "budget", "receipt", "cohort", "accounting",
                                 "train_config", "arm", "phase", "time", "cap", "calibration_files", "benchmark_files"])
def test_different_package_or_data_is_refused(bundle, deployed_sources, bad, monkeypatch, tmp_path):
    release, args = release_call(bundle, "CN", "resume")
    monkeypatch.setattr(binding, "require_binding", lambda: {"review_commit": "b" * 40})
    keys = {"review": "review_pin", "source": "source_sha256", "budget": "measured_budget_sha256",
            "receipt": "calibration_sha256", "cohort": "cohort_sha256", "train_config": "config_sha256"}
    if bad in keys:
        release[keys[bad]] = "a" * 64
    elif bad in ("decision", "accounting"):
        release["scientific_decision_pin" if bad == "decision" else "audit_sacct"]["sha256"] = "a" * 64
    elif bad == "arm":
        release["arm"] = "C0"
    elif bad == "phase":
        release["phase"] = "initial"
    elif bad == "time":
        args["time_limit_s"] += 1
    elif bad == "cap":
        release["approved_training_gpu_hours"] = 132
    elif bad == "calibration_files":
        (tmp_path / "config.json").write_text("{}")
        args["calibration_run_dir"] = tmp_path
    elif bad == "benchmark_files":
        args["benchmark_paths"]["CN"] = args["benchmark_paths"]["CR"]
    with pytest.raises(ValueError):
        E.validate_training(release, **args)


def test_tampered_calibration_cannot_validate_scientific_recipe(bundle, deployed_sources):
    _, _, receipt, _, configs = bundle
    changed = copy.deepcopy(receipt)
    changed["weights"]["nce"] = 0
    cfg = json.loads(configs["CN.5000.config.json"].read_bytes())
    with pytest.raises(ValueError, match="unrecognized calibration"):
        runner.validate_recipe(cfg, "training", changed, E.CALIBRATION.parent / "calibration")


def test_production_receipts_remain_frozen_and_generic_gate_closed(bundle):
    release, _ = release_call(bundle, "CN", "resume")
    old, _ = historical()
    assert old["status"] == "FAILED_REQUIRES_REVIEW"
    import contrastive_benchmark_readout
    # The generic gate must reject this status, even with an otherwise authenticated old report.
    from unittest.mock import patch
    with patch.object(contrastive_benchmark_readout, "authenticate_preflight", return_value=old):
        with pytest.raises(ValueError, match="did not all pass"):
            runner.validate_measured_budget(E.HISTORICAL, release, {}, {a: None for a in E.ARMS})
