"""One reviewed replacement of 110748. No network, cluster, live ledger or submission."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import c0_recovery as jobs
from release import c0_review as review
from release import finish_review
from release import contrastive_extension_jobs as base
from release.contrastive_long_binding import git

SHA = "a" * 40


def test_recovery_scope_and_times():
    for cell in jobs.CELLS:
        checkout = cell == "checkout"
        args = jobs.submit_arguments(cell, SHA)
        assert args[args.index("--agente") + 1] == "gpt"
        assert jobs.job_id(cell) in args and "--dopo" not in args and "--no-requeue" in args
        assert float(args[args.index("--gpu-ore") + 1]) == (0 if checkout else 69000 / 900)
        assert ("--time=00:04:00" if checkout else "--time=19:10:00") in args
        assert jobs.CAMPAIGN in args and jobs.CAMPAIGN != base.CAMPAIGN
        assert ("--cpus-per-task=4" if checkout else "--cpus-per-task=32") in args
        if not checkout:
            assert "TORCH_DIST_INIT_BARRIER=1" in args[-3]
            assert args[-2:] == [str(jobs.CHECKOUT / jobs.LAUNCHER), "C0-39237"]
    for cell in ("CN-39237", "CR-39237", "C0-49046", "C0-33000"):
        with pytest.raises(ValueError, match="outside"):
            jobs.submit_arguments(cell, SHA)
    assert jobs.limit(0) == 68700 and jobs.limit(23086) == 45614
    for bad in (23087, 69000, -1, True, 2.5):
        with pytest.raises(ValueError, match="time"):
            jobs.limit(bad)
    subprocess.run(["bash", "-n", str(jobs.ROOT / jobs.LAUNCHER)], check=True)


@pytest.mark.parametrize("ref", [review.proof.REVIEW_REF, "refs/remotes/origin/claude/scaling-49046-ops-20261123"])
def test_separate_candidate_and_review_with_both_proofs(tmp_path, ref):
    root = tmp_path / "fixture"
    root.mkdir()
    git(root, "init", "-q", "-b", "science")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    for path in [*map(Path, review.EXTRA), review.AREA / "inventory.json",
                 base.binding.AREA / "inventory.json", base.binding.AREA / "estimate.json"]:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(jobs.ROOT / path, root / path)
    git(root, "add", ".")
    git(root, "commit", "-qm", "test candidate")
    candidate = git(root, "rev-parse", "HEAD").decode().strip()
    with pytest.raises(ValueError, match="REVIEW_REQUIRED"):
        review.require_binding(root)
    with pytest.raises(ValueError, match="wrong recovery"):
        review.verify(root, candidate, jobs.read(root / review.AREA / "original_binding.json"))
    git(root, "checkout", "-qb", "test-review")
    text = root / review.REVIEW
    text.parent.mkdir(parents=True)
    data = review.block(root, candidate)
    for pin in ("budget_sha256", "failed_receipt_sha256", "parent_job", "operator", "reviewed_commit", None):
        payload = {**data, pin: "wrong"} if pin else data
        text.write_text("```contrastive-c0-recovery-review\n" + json.dumps(payload) + "\n```\n")
        git(root, "add", ".")
        git(root, "commit", "-qm", "test review")
        reviewer = git(root, "rev-parse", "HEAD").decode().strip()
        git(root, "update-ref", ref, reviewer)
        git(root, "checkout", "-q", "science")
        if pin:
            with pytest.raises(ValueError, match="one favorable"):
                review.bind(reviewer, root)
            git(root, "checkout", "-q", "test-review")
    git(root, "update-ref", "-d", ref)
    with pytest.raises(ValueError, match="not published"):
        review.bind(reviewer, root)
    git(root, "update-ref", ref, reviewer)
    review.bind(reviewer, root)
    git(root, "add", ".")
    git(root, "commit", "-qm", "test binding")
    git(root, "update-ref", "-d", ref)
    signed = review.require_binding(root)
    assert signed["parent_pins"] == {"C0": data["parent_pins"]}
    assert signed["reviewed_commit"] == candidate
    git(root, "commit", "--allow-empty", "-qm", "later change")
    with pytest.raises(ValueError, match="REVIEW_REQUIRED"):
        review.require_binding(root)


def test_no_stale_ledger_wrong_accounting_or_duplicates(tmp_path):
    def entry(logical, sha, number):
        folder = tmp_path / logical
        folder.mkdir()
        jobs.write(folder / "state.json", dict(id=logical, campagna=jobs.CAMPAIGN, codice_sha=sha,
                                               job_slurm=number, stato="sottomesso", agente=jobs.OPERATOR))
    entry(jobs.PREVIOUS_ID, review.OLD_DEPLOY, 110748)
    log = tmp_path / "sacct"
    row = review.evidence()[1]["accounting"] + "\n"
    log.write_text(row)
    jobs.prerequisites("checkout", SHA, tmp_path, log)
    name = jobs.job_id("checkout")
    entry(name, SHA, 99)
    with pytest.raises(ValueError, match="already used"):
        jobs.prerequisites("checkout", SHA, tmp_path, log)
    done = f"99|{name}|COMPLETED|0:0|46\n"
    for invalid in [row, done, row + done * 2, row + done.replace("0:0", "1:0"),
                    row.replace("FAILED", "PENDING") + done, row + done.replace("99|", "100|")]:
        log.write_text(invalid)
        with pytest.raises(ValueError, match="accounting|checkout"):
            jobs.prerequisites(jobs.CELL, SHA, tmp_path, log)
    log.write_text(row + done)
    jobs.prerequisites(jobs.CELL, SHA, tmp_path, log)
    stamp = time.time() - 301
    os.utime(log, (stamp, stamp))
    with pytest.raises(ValueError, match="refresh"):
        jobs.prerequisites(jobs.CELL, SHA, tmp_path, log)
    entry(jobs.job_id(jobs.CELL), SHA, 101)
    with pytest.raises(ValueError, match="already used"):
        jobs.prerequisites(jobs.CELL, SHA, tmp_path, log)


@pytest.fixture
def signed(tmp_path, monkeypatch):
    record = dict(reviewed_commit="b"*40, review_commit="c"*40, deployment_commit=SHA,
                  parent_pins={"C0": review.evidence()[0]})
    monkeypatch.setattr(jobs, "CHECKOUT", jobs.ROOT)
    monkeypatch.setenv("EXPECTED_SHA", SHA)
    monkeypatch.setattr(review, "require_binding", lambda: record)
    # Exercise the historical controller as a unit under the current frozen tree.
    # Its actual old package gate must reject this checkout (tested separately).
    monkeypatch.setattr(review, "check_inventory", finish_review.check_inventory)
    monkeypatch.setattr(jobs.old, "ARCHIVE", tmp_path / "history")
    folder = base.archive("C0", 19618)
    folder.mkdir(parents=True)
    shutil.copyfile(base.AREA / "parents/C0-19618.json", folder / "phase_receipt.json")
    return record


def test_exact_parent_recipe_time_and_unmodified_training_source(signed):
    release = jobs.release_for(signed, 120)
    assert release["time_limit_s"] == 68580 and release["parent_slurm_job_id"] == "67014911"
    assert release["source_sha256"] == review.TRAINER
    assert release["config_sha256"] == base.recipe_hashes()["C0.39237.config.json"]
    assert release["resume_checkpoint_sha256"] == "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58"
    base.validate_extension_release(release, jobs.BUDGET, 68580)
    for key in ("config_sha256", "review_pin", "parent_slurm_job_id", "resume_checkpoint_sha256",
                "resume_summary_sha256", "measured_budget_sha256", "endpoint", "time_limit_s", "arm",
                "failed_receipt_sha256", "supersedes_failed_job", "source_sha256", "recovery_campaign"):
        with pytest.raises(ValueError, match="wrong C0"):
            base.validate_extension_release({**release, key: "wrong"}, jobs.BUDGET, 68580)
    with pytest.raises(ValueError, match="wrong C0"):
        base.validate_extension_release(release, base.BUDGET, 68580)
    with pytest.raises(ValueError, match="original WORK"):
        jobs.release_for({**signed, "parent_pins": {}}, 0)


def test_inventory_refuses_other_sources_or_recipes():
    with pytest.raises(ValueError, match="replacement inventory changed"):
        review.check_inventory()
    finish_review.check_inventory()
    for field in ("current", "recipes", "controls"):
        observed = base.inventory()
        observed[field]["unexpected"] = True
        with pytest.raises(ValueError, match="scientific sources"):
            review.check_inventory(observed)
        with pytest.raises(ValueError, match="scientific sources"):
            finish_review.check_inventory(observed)


@pytest.mark.parametrize("key", ["sessions", "arrays", "pose_sessions"])
def test_reject_partial_population(key):
    totals = dict(sessions=18972, pose_sessions=17074, arrays=53120)
    assert jobs.check_totals(totals) == totals
    with pytest.raises(ValueError, match="counts"):
        jobs.check_totals({**totals, key: totals[key] - 1})


@pytest.mark.parametrize("cell,latest", [("checkout", "2027-01-05T02:41:00+00:00"),
                                         (jobs.CELL, "2027-01-05T03:20:00+00:00")])
def test_bounded_wait_and_walltime_before_exposure(cell, latest):
    stamp = jobs.datetime.fromisoformat(latest).timestamp()
    assert jobs.latest_start(cell) == stamp
    assert "--deadline=" + jobs.DEADLINE[cell] in jobs.submit_arguments(cell, SHA)
    jobs.check_window(cell, stamp - 1)
    with pytest.raises(ValueError, match="SCRATCH"):
        jobs.check_window(cell, stamp)


@pytest.mark.parametrize("defect", ["scan", "first", "trainer", None])
def test_production_order_and_archive_outcomes(tmp_path, monkeypatch, signed, defect):
    from release import contrastive_extension_readout as readout
    from release import contrastive_c0_monitor as monitor
    control = tmp_path / "scratch/control" / jobs.CELL
    monkeypatch.setattr(jobs, "RUNS", tmp_path / "scratch")
    monkeypatch.setattr(jobs, "ARCHIVE", tmp_path / "work")
    monkeypatch.setenv("SLURM_JOB_ID", "112")
    monkeypatch.setattr(jobs, "check_failed_attempt", lambda: None)
    monkeypatch.setattr(jobs, "check_window", lambda *a: None)
    monkeypatch.setattr(base, "verified_parent", lambda *a: {})
    monkeypatch.setattr(base, "stage", lambda parent, out, receipt: out.mkdir(parents=True))
    monkeypatch.setattr(base, "check_final", lambda *a, **k: None)
    def fake_output(args, **kw):
        if args[0] == "scontrol":
            return ("JobId=112 JobName=" + jobs.job_id(jobs.CELL) + " NumNodes=1 NumCPUs=32 "
                    "Partition=boost_usr_prod QOS=normal TimeLimit=19:10:00 AllocTRES=mem=240G,gres/gpu=4")
        assert args[-1] == "scan" and kw["timeout"] == 1800
        return json.dumps(dict(sessions=18972, pose_sessions=17074, arrays=0 if defect == "scan" else 53120))
    monkeypatch.setattr(jobs.subprocess, "check_output", fake_output)
    calls = []
    def dry(cmd, check):
        assert cmd[-1] == "--validate-only" and check
        calls.append("dry")
    monkeypatch.setattr(jobs.subprocess, "run", dry)
    def train(cmd, out, folder, remaining):
        assert folder == control and 45614 <= remaining <= 68700
        assert "--nproc_per_node=4" in cmd and "--validate-only" not in cmd
        calls.append("train")
        if defect == "trainer":
            raise ValueError("worker died")
        for f in ("checkpoint.pt", "summary.json", "config.json", "metrics.jsonl", base.SNAPSHOT[jobs.END]):
            (out / f).write_bytes(b"fixture")
    monkeypatch.setattr(monitor, "run_monitored", train)
    monkeypatch.setattr(readout, "verify_phase", lambda *a: {"status": "PASSED"})
    status = "WAITING_FIRST_UPDATE" if defect == "first" else "FIRST_UPDATE_VERIFIED"
    monkeypatch.setattr(readout, "verify_first_update", lambda *a: {"status": status})
    if defect:
        with pytest.raises(RuntimeError, match={"first": "first update", "scan": "session counts",
                                                "trainer": "worker died"}[defect]):
            jobs.execute(signed, False)
    else:
        jobs.execute(signed, False)
    assert calls == ([] if defect == "scan" else ["dry", "train"])
    archived = jobs.read(jobs.ARCHIVE / "phase_receipt.json")
    assert archived == jobs.read(control / "phase_receipt.json")
    assert archived["status"] == ("FAILED_REQUIRES_REVIEW" if defect else "PASSED")
    if not defect:
        assert archived["observations"] == {"status": "PASSED"}
        assert "first_update.json" in archived["files"]
    with pytest.raises(ValueError, match="existing C0"):
        jobs.execute(signed, False)
