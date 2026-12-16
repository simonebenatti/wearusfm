"""Recipes and scientific input checks for the two explicit 30M continuations.

The first parent belongs to the reviewed December 3 code. The second parent
belongs to this extension. A new review binds the extension and its budget.
"""
import json
from pathlib import Path

from release import contrastive_long_evidence as historical


CAMPAIGN = "contrastive-extension-20261216"
PARENTS = {39237: 19618, 49046: 39237}


def recipe(arm, endpoint):
    """Derive from the authenticated 19,618 config. WSD already spans 49,046."""
    if arm not in historical.ARMS or type(endpoint) is not int or endpoint not in PARENTS:
        raise ValueError("unknown contrastive extension arm or endpoint")
    _, originals, _ = historical.checked_recipes()
    return {**originals[f"{arm}.19618.config.json"], "max_steps": endpoint}


def recipe_bytes(arm, endpoint):
    return (json.dumps(recipe(arm, endpoint), indent=2, allow_nan=False) + "\n").encode()


def recipe_hashes():
    return {f"{arm}.{step}.config.json": historical.digest(recipe_bytes(arm, step))
            for arm in historical.ARMS for step in PARENTS}


def validate_roots(arm, roots):
    job = historical.BASE / "releases/benchmark_20261121" / f"benchmark_{arm}.job.json"
    if list(map(str, roots)) != json.loads(job.read_bytes())["roots"]:
        raise ValueError("extension data roots or their priority changed")


def validate_training(release, config_path, calibration_path, time_limit_s, *, audit_path,
                      cohort_path, calibration_run_dir, budget_path, benchmark_paths):
    """Validate the reviewed release after the runner has authenticated all four data files."""
    from contrastive_release import validate_audit_accounting
    from release.contrastive_extension_jobs import validate_extension_release, verify_sources

    arm, endpoint = release.get("arm"), release.get("endpoint")
    expected = recipe_bytes(arm, endpoint)
    if (release.get("campaign") != CAMPAIGN or release.get("phase") != "resume"
            or release.get("config_sha256") != historical.digest(expected)
            or Path(config_path).read_bytes() != expected):
        raise ValueError("extension requires its exact continuation recipe")
    if release["source_sha256"] != verify_sources():
        raise ValueError("extension scientific inventory differs")
    validate_extension_release(release, budget_path, time_limit_s)

    cohort, _, _ = historical.checked_recipes(cohort_path)
    receipt = historical.checked_calibration(
        historical.checked_json(calibration_path, historical.CALIBRATION_SHA), calibration_run_dir)
    if (release.get("calibration_sha256") != historical.CALIBRATION_SHA
            or release.get("cohort_sha256") != historical.COHORT_SHA
            or receipt["initial_state_sha256"] != cohort["initial_state_sha256"]
            or release["inputs"] != receipt["input_sha256"]):
        raise ValueError("extension calibration, cohort or training inputs differ")

    # The original failure and its explanation are both required. Neither the
    # historical budget nor the historical review can release a new allocation.
    report = historical.checked_json(
        historical.HISTORICAL, historical.READOUT_SHA, gzip_sha=historical.READOUT_GZIP_SHA)
    diagnostic = historical.checked_json(
        historical.DIAGNOSTIC, historical.DIAGNOSTIC_SHA, gzip_sha=historical.DIAGNOSTIC_GZIP_SHA)
    historical.check_explained_finding(report, diagnostic)
    decision = historical.checked_json(historical.DECISIONS, historical.DECISIONS_SHA)
    if (release["ddp_resume_policy"] != decision["D-2"]["ddp_resume_policy"]
            or report["source_sha256"] != historical.sources.OLD_SOURCE
            or report["initial_state_sha256"] != cohort["initial_state_sha256"]
            or report["cohort_sha256"] != historical.COHORT_SHA
            or report["calibration_sha256"] != historical.CALIBRATION_SHA):
        raise ValueError("extension policy or historical preflight differs")
    audit = historical.checked_json(audit_path, report["cpu_audit_sha256"])
    if (audit["passed"] is not True or audit["inputs"] != receipt["input_sha256"]
            or release.get("audit_sha256") != report["cpu_audit_sha256"]
            or release.get("audit_sacct") != historical.pin(historical.ACCOUNTING)
            or validate_audit_accounting(audit_path, release["audit_sacct"], expected_job_id="64937087",
                                         expected_source=historical.sources.OLD_SOURCE) != report["audit_accounting"]):
        raise ValueError("extension requires the original completed audit and accounting")
    estimate = historical.checked_json(historical.BUDGET, historical.BUDGET_SHA)
    historical.check_benchmarks(benchmark_paths, report, cohort, receipt, estimate)
    accounting = historical.BASE / "benchmark_execution_20261121/allocation.sacct.tsv"
    if (estimate["readout_original_sha256"] != historical.READOUT_SHA
            or estimate["benchmark_sacct_sha256"] != historical.digest(accounting.read_bytes())):
        raise ValueError("historical benchmark accounting changed")
    return cohort


def parent_source(release):
    if PARENTS[release["endpoint"]] == 19618:
        return historical.sources.RELEASE_SOURCE
    return release["source_sha256"]


def validate_parent(release, summary, state):
    """Check the parent itself as well as the external file pins and receipt."""
    import torch
    from wearusfm.training.pairing import state_sha256

    parent = PARENTS[release["endpoint"]]
    previous = 5000 if parent == 19618 else PARENTS[parent]
    policy = release["ddp_resume_policy"]
    warmup = {"policy": policy, "checkpoint_step": previous, "applied_before_update": previous + 1}
    provenance = {"source_sha256": parent_source(release), "cohort_sha256": release["cohort_sha256"],
                  "calibration_sha256": release["calibration_sha256"], "input_sha256": release["inputs"]}
    cfg = {**recipe(release["arm"], release["endpoint"]), "max_steps": parent}
    stream = {"num_workers": 6, "segment": cfg["stream_segment"], "world_size": 4}
    c = summary["contrastive"]
    if (state.get("config") != cfg or state.get("stream") != stream or not state.get("data_signature")
            or state.get("ddp_resume_policy") != policy
            or state.get("contrastive_provenance") != provenance
            or summary.get("contrastive_resume_warmup") != warmup
            or summary.get("world_size") != 4 or summary.get("workers_per_rank") != 6
            or summary.get("batch_per_process") != 8 or c.get("config") != cfg["contrastive"]
            or c.get("queue_last_step") != parent - 1 or c.get("optimizer_updates") != parent
            or state.get("pose_stats_sha256") != release["inputs"]["pose_stats"]
            or summary.get("pose_stats_sha256") != release["inputs"]["pose_stats"]):
        raise ValueError("extension parent recipe, stream, warm-up, provenance or progress differs")
    # ContrastiveConfig normalizes grad_steps and exemptions to tuples. The
    # trainer JSON represents both as lists, as does the pinned recipe.
    runtime = state["contrastive_state"]
    blocks, partial = divmod(parent - c["config"]["fill_steps"], c["config"]["coverage_block"])
    if (runtime.get("schema") != 1 or json.loads(json.dumps(runtime.get("config"))) != cfg["contrastive"]
            or not runtime.get("expected_datasets") or runtime["expected_datasets"] != c.get("expected_datasets")
            or len(runtime.get("coverage_reports", [])) != blocks
            or runtime["coverage_reports"] != c.get("coverage_completed_blocks")
            or any(block.get("passed") is not True for block in runtime["coverage_reports"])
            or c.get("coverage_failed_block") is not None
            or runtime.get("coverage", {}).get("updates") != partial
            or c.get("coverage_partial_block", {}).get("updates") != partial):
        raise ValueError("extension parent contrastive state differs from its summary")
    for model in ("student", "teacher"):
        if not state.get(model) or state_sha256(state[model]) != c.get(f"final_{model}_sha256"):
            raise ValueError(f"extension parent {model} differs from its summary")
    optimizer = state.get("optimizer", {})
    if not optimizer.get("param_groups") or not optimizer.get("state"):
        raise ValueError("extension parent has no AdamW state")
    for rank in state["rank_rng"]:
        for key in ("torch_rng", "cuda_rng"):
            rng = rank.get(key)
            if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1 or not rng.numel():
                raise ValueError(f"extension parent missing per-rank {key}")
