"""The single signed exception for RMS100/fast125 long training on 03/12.

Historical reports and gates keep their original interpretation. Byte pins are
checked before reading them, then the narrow D-1 finding is verified by content.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path

from release import contrastive_long_sources as sources

ROOT = sources.ROOT
BASE = ROOT / "results/infra/contrastive_targets_20261118"
PROPOSAL = BASE / "training_proposal_20261202"
DIRECTORY = BASE / "training_release_20261203"
CALIBRATION = BASE / "calibration_execution_20261121/calibration_report.json"
COHORT = BASE / "releases/benchmark_20261121/cohort/cohort.json"
ACCOUNTING = BASE / "audit_execution_20261120/audit_accounting.json"
HISTORICAL = BASE / "readout_execution_20261121/preflight_readout.json.gz"
DIAGNOSTIC = DIRECTORY / "cn_restart_report.json.gz"
DECISIONS = DIRECTORY / "decisions.json"
BUDGET = PROPOSAL / "estimate.json"
CAMPAIGN = "contrastive-long-20261203"
ARMS = ("C0", "CN", "CR")
PHASES = {"initial": 5000, "resume": 19618}
CALIBRATION_SHA = "20cb900522b62b46f17d1b65cbbe1ef579a4cdd5e935a7ab31b7a309ed516532"
COHORT_SHA = "2e611964c76c6f8e7622a89ecb407c1175ec31502e77b2a64d66efb5236b9c3a"
PROPOSAL_SHA = "b7075bce46e7247b8c3a9bd8724a1ec1a2d9c5e237d0a449cb54d520a83e4ed5"
DECISIONS_SHA = "b679159eee385f1370b503f2bcaf500130a2f1a61e2862998ec01c07dab36164"
BUDGET_SHA = "0880c156947e2e364a9604d37a556af1c3df2364b5140b125748e611fce04b46"
READOUT_SHA = "d4300a2e31c85b39f1f36b8f3146886811d70fe9e24c2d0a9d07e683e84cd4b8"
DIAGNOSTIC_SHA = "9672c8ecb83b5590e4ce14e577aebda322ac6754b7f52670ab8719e395795ccb"
READOUT_GZIP_SHA = "497fc3ba4bb217da295e4ed8fec592cd0379e2e973bac210b4093387777c3799"
DIAGNOSTIC_GZIP_SHA = "f2bff89843446d2bd0484ed7ad6d3d0082bb889009a2523bbdefc83c2a470e6d"
FAILURE = "FAILED_REQUIRES_REVIEW"


def require(condition, reason):
    if not condition:
        raise ValueError(f"{CAMPAIGN}: {reason}")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checked_json(path, expected, *, gzip_sha=None):
    require(path is not None, "missing required evidence")
    raw = Path(path).read_bytes()
    if gzip_sha is not None:
        require(digest(raw) == gzip_sha, f"compressed artifact differs: {Path(path).name}")
        raw = gzip.decompress(raw)
    require(digest(raw) == expected, f"content differs: {Path(path).name}")
    return json.loads(raw)


def pin(path):
    path = Path(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path.read_bytes()),
            "bytes": path.stat().st_size}


def checked_calibration(receipt, run_dir):
    origin = checked_json(CALIBRATION, CALIBRATION_SHA)
    require(receipt == origin and run_dir is not None, "unrecognized calibration receipt or directory")
    require(origin["status"] == "PASSED_FOR_REVIEW" and not origin["failure_reasons"]
            and origin["source_sha256"] == sources.OLD_SOURCE, "historical calibration did not pass")
    require(set(origin["inputs"]) == {"config.json", "summary.json", "metrics.jsonl"}, "calibration file set differs")
    for name, binding in origin["inputs"].items():
        raw = (Path(run_dir) / name).read_bytes()
        require(binding == {"path": name, "bytes": len(raw), "sha256": digest(raw)}, f"calibration input {name}")
    return origin


def checked_recipes(cohort_path=COHORT):
    cohort = checked_json(cohort_path, COHORT_SHA)
    plan = checked_json(PROPOSAL / "plan.json", PROPOSAL_SHA)
    require(cohort["source_sha256"] == sources.OLD_SOURCE and cohort["calibration_sha256"] == CALIBRATION_SHA
            and set(cohort["configs"]) == set(ARMS), "historical cohort identity")
    recipes = {}
    derived = {}
    for arm, binding in cohort["configs"].items():
        raw = (Path(cohort_path).parent / binding["path"]).read_bytes()
        require(binding == {"path": f"{arm}.config.json", "bytes": len(raw), "sha256": digest(raw)}, f"{arm} cohort config")
        cfg = json.loads(raw)
        require(cfg["contrastive"]["arm"] == arm and cfg["max_steps"] == 576
                and cfg["schedule"]["keep_checkpoints"] == [544, 5000, 19618], "historical benchmark dose")
        cfg["schedule"]["keep_checkpoints"] = [5000, 19618]
        for endpoint in PHASES.values():
            candidate = {**cfg, "max_steps": endpoint}
            name = f"{arm}.{endpoint}.config.json"
            recipes[name] = candidate
            derived[name] = digest((json.dumps(candidate, indent=2, allow_nan=False) + "\n").encode())
    require(derived == plan["config_sha256"], "six signed recipe hashes differ")
    return cohort, recipes, derived


def training_recipe(arm, endpoint, receipt, run_dir):
    sources.verify(sources.RELEASE_SOURCE)
    checked_calibration(receipt, run_dir)
    return checked_recipes()[1][f"{arm}.{endpoint}.config.json"]


def check_explained_finding(r, diagnostic):
    require(r["status"] == FAILURE and r["training_approved"] is False
            and r["failure_reasons"] == ["CN: common-checkpoint historical bounds or invariants failed"]
            and r["inconclusive_reasons"] == [] and set(r["arms"]) == set(ARMS),
            "preflight has a different or inconclusive finding")
    require(r["zero_weight_parity"]["assessment"]["status"] == "PASSED"
            and r["numeric_context_across_runs"]["status"] == "PASSED", "numeric profile or zero-weight parity")
    moments = {f"optimizer.state.{index}.exp_avg" for index in range(266, 270)}
    for arm in ("CN", "CR"):
        resume = r["arms"][arm]["resume"]
        require(resume["arm"] == arm and resume["training_approved"] is False
                and resume["steps"] == [544, 576] and not resume["boundary_mismatches"]
                and not resume["missing_active_support"] and resume["historical_one_percent_gate_applied"] is True
                and resume["status"] == (FAILURE if arm == "CN" else "PASSED")
                and resume["passed"] is (arm == "CR"), f"different historical restart status for {arm}")
        require(set(resume["pairs"]) == {"continuous__reload_a", "continuous__reload_b", "reload_a__reload_b"},
                "historical restart pair set")
        checkpoints = {name: pair["final_checkpoint_sha256"] for name, pair in resume["pairs"].items()}
        first = checkpoints["continuous__reload_a"]
        second = checkpoints["continuous__reload_b"]
        require(first["continuous"] == second["continuous"] == r["arms"][arm]["evidence_sha256"]["checkpoint.pt"]
                and checkpoints["reload_a__reload_b"] ==
                {"reload_a": first["reload_a"], "reload_b": second["reload_b"]}, "historical checkpoint identity")
        for pair, comparison in resume["pairs"].items():
            replicas = pair == "reload_a__reload_b"
            allowed = moments if arm == "CN" and not replicas else set()
            norms = comparison["floating_tensor_relative_to_left"]
            require(len(norms) == 6520 and all(math.isfinite(x) and x >= 0 for x in norms.values()),
                    "missing or invalid floating-state comparison")
            actual = {k for k, v in norms.items() if v > .01}
            require(actual == allowed and comparison["bound"] == .01 and comparison["passed"] is (not allowed)
                    and comparison["input_rng_counter_order_differences"] == []
                    and comparison["floating_state_errors"] == {k: {"bound": .01, "relative_error": norms[k]} for k in allowed}
                    and sorted(comparison["failure_reasons"]) ==
                    sorted(f"{k}: floating tensor exceeds historical 1%" for k in allowed),
                    f"historical failure outside signed four moments: {arm}/{pair}")
            motion = comparison["relative_to_left_displacement_from_initial"]
            require(set(motion) == {"student", "teacher"} and all(0 <= x <= .01 for x in motion.values()),
                    "student or teacher outside gate")
            if replicas:
                require(max(norms.values()) == 0 and max(motion.values()) == 0
                        and len(set(comparison["final_checkpoint_sha256"].values())) == 1, "A/B replicas differ")
    cn = r["arms"]["CN"]["resume"]
    ends = cn["pairs"]["continuous__reload_a"]["final_checkpoint_sha256"]
    hist = diagnostic["historical"]
    require(diagnostic["status"] == "SUPPORTED" and diagnostic["training_approved"] is False
            and diagnostic["historical_status"] == FAILURE and diagnostic["update_observed"] == 545
            and hist["report_sha256"] == READOUT_SHA and hist["fork_sha256"] == cn["fork_sha256"]
            and hist["reference_endpoint_sha256"] == {"ordinary": ends["reload_a"], "warm": ends["continuous"]}
            and diagnostic["actual_endpoint_sha256"]["ordinary"] == ends["reload_a"]
            and diagnostic["endpoint"]["ordinary"]["exact_payload"] is True
            and diagnostic["endpoint"]["warm"]["exact_scientific_payload"] is True,
            "diagnostic does not explain this historical restart")


def check_benchmarks(paths, report, cohort, receipt, estimate):
    require(isinstance(paths, dict) and set(paths) == set(ARMS), "all three measured benchmarks required")
    provenance = {"source_sha256": sources.OLD_SOURCE, "calibration_sha256": CALIBRATION_SHA,
                  "cohort_sha256": COHORT_SHA, "input_sha256": receipt["input_sha256"]}
    for arm, summary_path in paths.items():
        evidence = report["arms"][arm]["evidence_sha256"]
        cost = estimate["arms"][arm]
        require(evidence["summary.json"] == report["benchmark_summaries"][arm] == cost["summary_sha256"]
                and evidence["metrics.jsonl"] == cost["metrics_sha256"], f"historical benchmark/estimate: {arm}")
        for name, value in evidence.items():
            if name != "checkpoint.pt":  # tensors remain on Leonardo; their digests are in the pinned readout
                require(digest((Path(summary_path).parent / name).read_bytes()) == value, f"{arm} benchmark {name}")
        summary = checked_json(summary_path, evidence["summary.json"])
        c = summary["contrastive"]
        require(summary["steps"] == 576 and summary["world_size"] == 4 and summary["stopped"] == "max_steps"
                and c["config"]["arm"] == arm and c["initial_sha256"] == cohort["initial_state_sha256"]
                and c["provenance"] == provenance, f"historical benchmark identity: {arm}")


def validate_training(release, config_path, input_paths, calibration_path, time_limit_s, *, audit_path,
                      cohort_path, calibration_run_dir, budget_path, benchmark_paths):
    from contrastive_release import validate_audit_accounting
    from release.contrastive_long_binding import require_binding

    require(release["campaign"] == CAMPAIGN and release["stage"] == "training"
            and release["status"] == "APPROVED_FOR_TRAINING", "not the signed long campaign")
    binding = require_binding()
    require(release["review_pin"] == binding["review_commit"], "release review binding")
    sources.verify(release["source_sha256"])
    decision = checked_json(DECISIONS, DECISIONS_SHA)
    estimate = checked_json(budget_path, BUDGET_SHA)
    require(release["scientific_decision_pin"] == pin(DECISIONS)
            and release["budget_decision_pin"] == decision["D-3"]["estimate"] == pin(BUDGET)
            and release["measured_budget_sha256"] == BUDGET_SHA, "signed decision/budget pin")
    arm, phase = release["arm"], release["phase"]
    require(arm in ARMS and phase in PHASES and release["ddp_resume_policy"] == decision["D-2"]["ddp_resume_policy"],
            "unapproved arm, phase or DDP policy")
    expected = f"{arm}.{PHASES[phase]}.config.json"
    cohort, _, recipes = checked_recipes(cohort_path)
    require(release["config_sha256"] == recipes[expected] == digest(Path(config_path).read_bytes()), "phase recipe SHA")
    receipt = checked_calibration(checked_json(calibration_path, CALIBRATION_SHA), calibration_run_dir)
    require(release["calibration_sha256"] == CALIBRATION_SHA and release["cohort_sha256"] == COHORT_SHA
            and receipt["initial_state_sha256"] == cohort["initial_state_sha256"]
            and release["inputs"] == receipt["input_sha256"]
            and set(input_paths) == set(receipt["input_sha256"]), "input, cohort or calibration identity")
    # validate_release already compares each real input to release.inputs before dispatch.
    report = checked_json(HISTORICAL, READOUT_SHA, gzip_sha=READOUT_GZIP_SHA)
    diagnostic = checked_json(DIAGNOSTIC, DIAGNOSTIC_SHA, gzip_sha=DIAGNOSTIC_GZIP_SHA)
    check_explained_finding(report, diagnostic)
    require(report["source_sha256"] == sources.OLD_SOURCE and report["initial_state_sha256"] == cohort["initial_state_sha256"]
            and report["cohort_sha256"] == COHORT_SHA and report["calibration_sha256"] == CALIBRATION_SHA,
            "historical readout/calibration mismatch")
    audit = checked_json(audit_path, report["cpu_audit_sha256"])
    require(audit["passed"] is True and audit["inputs"] == receipt["input_sha256"]
            and release["audit_sha256"] == report["cpu_audit_sha256"]
            and release["audit_sacct"] == pin(ACCOUNTING)
            and validate_audit_accounting(audit_path, release["audit_sacct"], expected_job_id="64937087",
                                         expected_source=sources.OLD_SOURCE) == report["audit_accounting"],
            "completed CPU audit and accounting")
    check_benchmarks(benchmark_paths, report, cohort, receipt, estimate)
    require(estimate["readout_original_sha256"] == READOUT_SHA
            and estimate["benchmark_sacct_sha256"] == digest((BASE / "benchmark_execution_20261121/allocation.sacct.tsv").read_bytes()),
            "benchmark accounting or budget readout differs")
    caps = report["training_allocations_gpu_hours_by_phase"]
    for measured_arm, cost in estimate["arms"].items():
        for cell in cost["phases"]:
            wall = cell["requested_wall_s"]
            require(wall * 4 / 3600 == caps[measured_arm][str(cell["end_step"])], "measured phase allocation differs")
            if measured_arm == arm and cell["end_step"] == PHASES[phase]:
                require(release["time_limit_s"] == time_limit_s == wall - 300, "phase allocation minus 300 s required")
    require(sum(sum(row.values()) for row in caps.values()) == release["approved_training_gpu_hours"]
            == estimate["requested_including_checkout"]["gpu_h"] == decision["D-3"]["requested_gpu_hours"],
            "signed three-arm resource allocation")
    return cohort
