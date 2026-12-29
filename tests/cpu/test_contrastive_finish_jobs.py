"""Five continuation paths on a temporary filesystem. No live job or network."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import contrastive_run as runner
from release import finish_49046 as job
from release import contrastive_long_evidence as historical
from release import contrastive_extension_readout as readout
from release import contrastive_c0_monitor as monitor

base, review = job.base, job.review
DEPLOY = "9" * 40
HISTORY = {"CN": "21714", "CR": "21716", "C0": "67014911"}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def signed(tmp_path, monkeypatch):
    # The authentic C0, 19619 and 39237 receipts are never edited.
    # CN/CR raw receipts live on WORK. Synthesize only their test envelopes
    # using the reviewed digests for every pinned file, and two future outputs.
    record = dict(reviewed_commit="a"*40, review_commit="b"*40, deployment_commit=DEPLOY,
                  parent_pins=review.evidence())
    monkeypatch.setattr(job, "CHECKOUT", job.ROOT)
    monkeypatch.setenv("EXPECTED_SHA", DEPLOY)
    monkeypatch.setattr(review, "require_binding", lambda: record)
    monkeypatch.setattr(job.old, "ARCHIVE", tmp_path / "long")
    monkeypatch.setattr(job.c0_recovery, "ARCHIVE", tmp_path / "recovery")
    monkeypatch.setattr(job.c0_recovery, "RUNS", tmp_path / "recovery-scratch")
    monkeypatch.setattr(job, "ARCHIVE", tmp_path / "work")
    monkeypatch.setattr(job, "RUNS", tmp_path / "scratch")
    for arm, number in HISTORY.items():
        template = base.AREA / "parents/C0-19618.json"
        path = job.archive(arm, 19618) / "phase_receipt.json"
        path.parent.mkdir(parents=True)
        if arm == "C0":
            shutil.copyfile(template, path)
        else:
            rec = job.read(template)
            rec.update(cell=arm+"-19618", arm=arm, slurm_job_id=number)
            rec["observations"]["arm"] = arm
            for key, pin in record["parent_pins"][arm].items():
                if key != "receipt":
                    rec["files"][key]["sha256"] = pin
            save(path, rec)
            record["parent_pins"][arm]["receipt"] = job.identity(path)["sha256"]
    for arm in HISTORY:
        where = job.archive(arm, 39237)
        path = where / "phase_receipt.json"
        if arm == "C0":
            scratch = job.c0_recovery.RUNS
            where.mkdir(parents=True)
            shutil.copyfile(job.PINS / "C0-39237.json", path)
            shutil.copyfile(job.PINS / "C0-19619.json", where / "first_update.json")
        else:
            scratch = job.RUNS
            rec = job.read(job.PINS / "C0-39237.json")
            rec.update(cell=arm+"-39237", arm=arm, binding=record, slurm_job_id="800"+HISTORY[arm])
            rec["observations"]["arm"] = arm
            rec["files"]["checkpoint.pt"]["sha256"] = ("c" if arm == "CN" else "d") * 64
            save(path, rec)
        control = scratch / "control" / (arm+"-39237")
        control.mkdir(parents=True)
        shutil.copyfile(path, control / path.name)
    return record


@pytest.mark.parametrize("cell", job.CELLS)
def test_complete_runner_authentication(tmp_path, signed, monkeypatch, cell):
    arm, end = job.CELLS[cell]
    item = job.submit.allocation(cell)
    prep = 266
    release = job.release_for(cell, signed, prep)
    expected = HISTORY[arm] if end == 39237 else "474339" if arm == "C0" else "800"+HISTORY[arm]
    assert release["parent_slurm_job_id"] == expected
    assert release["time_limit_s"] == item["wall_s"] - 300 - prep
    assert release["ddp_resume_policy"] == "neutral_backward_v1"
    if arm == "C0":
        assert release["resume_checkpoint_sha256"] == review.REC_CP
    cfg = tmp_path / "recipe.json"
    cfg.write_bytes(base.recipe_bytes(arm, end))
    audit = tmp_path / "audit.json"
    audit.write_bytes(gzip.decompress((historical.ACCOUNTING.parent / "audit.json.gz").read_bytes()))
    files = {name: tmp_path / name for name in release["inputs"]}
    on_cluster = {path: release["inputs"][name] for name, path in files.items()}
    sha = runner.sha
    monkeypatch.setattr(runner, "sha", lambda path: on_cluster[path] if path in on_cluster else sha(path))
    benchmark = historical.BASE / "benchmark_execution_20261121"
    args = dict(config_path=cfg, input_paths=files, calibration_path=historical.CALIBRATION,
                calibration_run_dir=historical.CALIBRATION.parent / "calibration",
                cohort_path=historical.COHORT, audit_path=audit, time_limit_s=release["time_limit_s"],
                budget_path=job.BUDGET, benchmark_paths={k: benchmark/k/"summary.json" for k in HISTORY})
    assert runner.validate_release(release, "training", **args) == historical.checked_recipes()[0]
    for key in ("parent_slurm_job_id", "parent_receipt_sha256", "recovered_c0_receipt_sha256",
                "resume_checkpoint_sha256", "resume_summary_sha256", "deployment_commit", "source_sha256",
                "review_pin", "finish_campaign", "time_limit_s", "measured_budget_sha256", "ddp_resume_policy"):
        with pytest.raises(ValueError, match="unexpected release"):
            base.validate_extension_release({**release, key: "wrong"}, job.BUDGET, release["time_limit_s"])
    with pytest.raises(ValueError, match="wrong budget"):
        base.validate_extension_release(release, base.BUDGET, release["time_limit_s"])
    margin = item["trainer_limit_s"] - item["minimum_trainer_s"]
    assert job.limit(cell, margin) == item["minimum_trainer_s"]
    with pytest.raises(ValueError, match="insufficient time"):
        job.limit(cell, margin + 1)


def test_seven_receipts_and_archives_preflight():
    saved = job.ROOT / review.AREA / "preflight_coordinamento.json"
    assert job.identity(saved)["sha256"] == "b17eef52fe9f596b4f4c84fc9f29d8e39cc511bed6f041e6db730e62336c264e"
    proof = job.read(saved)
    assert proof["launch_eligible"] is False
    rows = {r["cell"]: r for r in proof["phase_receipts"]}
    assert len(rows) == 7 and len(proof["accounting"]) == 7
    assert all(r["sha256_matches"] is True for r in rows.values())
    assert sum(r["files_verified"] for r in rows.values()) == 159
    for arm, pins in review.evidence().items():
        row = rows[arm + "-19618"]
        assert row["receipt_sha256"] == pins["receipt"]
        assert row["checkpoint_sha256"] == pins["checkpoint.pt"]
        assert rows[arm + "-5000"]["receipt_sha256"] == job.identity(base.AREA / "parents" / (arm+"-5000.json"))["sha256"]
    assert rows["C0-39237"]["receipt_sha256"] == review.REC_PHASE
    assert rows["C0-39237"]["checkpoint_sha256"] == review.REC_CP


def test_recovery_is_mandatory_and_exact(signed, monkeypatch):
    calls = []
    monkeypatch.setattr(base, "check_accounting", lambda *args: calls.append(args))
    assert job.recovery_gate(signed)["slurm_job_id"] == "474339"
    assert calls == [("474339", review.REC_ID)]
    where = job.archive("C0", 39237)
    first, receipt = where / "first_update.json", where / "phase_receipt.json"
    first.write_bytes(first.read_bytes()+b" ")
    with pytest.raises(ValueError, match="19619"):
        job.recovery_gate(signed)
    save(receipt, {**job.read(receipt), "slurm_job_id": "110748"})
    with pytest.raises(ValueError, match="only recovered"):
        job.parent_for(job.LEAD, signed)
    with pytest.raises(ValueError, match="invalid cell"):
        job.limit("C0-39237", 0)


@pytest.mark.parametrize("arm", ("CN", "CR"))
def test_wrong_future_archive_must_stop(arm, signed, monkeypatch):
    monkeypatch.setattr(base, "check_accounting", lambda *args: None)
    with pytest.raises(ValueError, match="incomplete continuation archive"):
        job.verify_completed(arm, 39237, signed)
    path = job.archive(arm, 39237)/"phase_receipt.json"
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="SCRATCH and WORK"):
        job.parent_for(arm+"-49046", signed)
    with pytest.raises(ValueError, match="another deployment"):
        job.parent_for(arm+"-49046", {**signed, "deployment_commit": "b"*40})


@pytest.mark.parametrize("state", ["PENDING", "FAILED", "RUNNING", "COMPLETED"])
def test_lead_job_must_be_live_or_have_matching_completion(state, signed, monkeypatch):
    number = "9934"
    raw = job.read(job.PINS / "C0-39237.json")
    proof = dict(arm="C0", cell=job.LEAD, endpoint=49046, deployment_commit=DEPLOY, slurm_job_id=number,
                 status="FIRST_UPDATE_VERIFIED", update=39238, prefix_sha256=raw["files"]["metrics.jsonl"]["sha256"],
                 profiles={f"numeric_profile.resume49046.rank{r}.json": "a"*64 for r in range(4)})
    layout = raw["observations"]["O-A"]
    proof["O-A"] = {**layout, "updates": [*layout["updates"], 39238]}
    proof["O-C"] = {f"ddp_resume_warmup.step0039238.rank{r}.json": "b"*64 for r in range(4)}
    monkeypatch.setattr(job, "first_update", lambda *_: proof)
    monkeypatch.setattr(subprocess, "check_output",
                        lambda *a, **k: f"{number}|{job.job_id(job.LEAD)}|{state}|0:0")
    assert job.lead_proof("CN-39237", signed) is None
    if state in ("PENDING", "FAILED"):
        with pytest.raises(ValueError, match="neither running nor successful"):
            job.lead_proof("CN-49046", signed)
        return
    if state == "COMPLETED":
        rec = {**raw, "endpoint": 49046, "cell": job.LEAD, "binding": signed, "slurm_job_id": number}
        for folder in (job.archive("C0", 49046), job.RUNS/"control"/job.LEAD):
            save(folder / "phase_receipt.json", rec)
        first = job.archive("C0", 49046) / "first_update.json"
        save(first, {**proof, "update": 39237})
        with pytest.raises(ValueError, match="completed lead"):
            job.lead_proof("CN-49046", signed)
        save(first, proof)
    assert job.lead_proof("CR-49046", signed) == proof


@pytest.mark.parametrize("failure", [None, "parent", "scan", "training", "boundary", "archive"])
def test_complete_controller_in_order(tmp_path, signed, monkeypatch, failure):
    cell, number = job.LEAD, "7701"
    monkeypatch.setenv("SLURM_JOB_ID", number)
    monkeypatch.setattr(base, "check_accounting", lambda *args: None)
    monkeypatch.setattr(job.submit, "check_window", lambda *args: None)
    monkeypatch.setattr(job, "verified_parent", job.parent_for)
    monkeypatch.setattr(base, "stage", lambda parent, out, receipt: out.mkdir(parents=True))
    monkeypatch.setattr(base, "check_final", lambda *a, **k: None)
    calls = []
    def simulated(args, **kw):
        if args[0] == "scontrol":
            return (f"JobId={number} JobName={job.job_id(cell)} NumNodes=1 NumCPUs=32 "
                    "Partition=boost_usr_prod QOS=normal TimeLimit=05:30:00 AllocTRES=mem=240G,gres/gpu=4")
        if args[-1] == "--validate-only":
            calls.append("dry")
            return json.dumps(dict(recipe_valid=True, release_valid=True, execution_started=False,
                                   source_sha256=review.recovery.TRAINER,
                                   config_sha256=base.recipe_hashes()["C0.49046.config.json"]))
        assert args[-2:] == ["scan", cell] and kw["timeout"] == 1800
        calls.append("scan")
        return json.dumps(dict(sessions=18972, pose_sessions=17074, arrays=53120,
                               metadata_and_header_inventory_sha256="wrong" if failure == "scan" else review.HEADER_DIGEST))
    monkeypatch.setattr(subprocess, "check_output", simulated)
    def train(cmd, out, control, remaining, *, cell):
        assert cell == job.LEAD and "--nproc_per_node=4" in cmd and "--validate-only" not in cmd
        assert 12978 <= remaining <= 19500
        assert job.read(control/"release.json")["parent_slurm_job_id"] == "474339"
        calls.append("train")
        if failure == "training":
            raise ValueError("training failed")
        for f in ("checkpoint.pt", "summary.json", "config.json", "metrics.jsonl", base.SNAPSHOT[49046]):
            if f != base.SNAPSHOT[49046] or failure != "archive":
                (out / f).write_bytes(b"fixture")
    monkeypatch.setattr(monitor, "run_monitored", train)
    monkeypatch.setattr(readout, "verify_phase", lambda *a: {"status": "PASSED"})
    status = "WAITING_FIRST_UPDATE" if failure == "boundary" else "FIRST_UPDATE_VERIFIED"
    monkeypatch.setattr(readout, "verify_first_update", lambda *a: {"status": status})
    login = job.execute(cell, signed, True)
    assert not (job.RUNS / "control" / cell).exists()
    assert not (job.RUNS / "runs" / cell).exists()
    assert not job.archive("C0", 49046).exists()
    assert login["parent_job"] == "474339" and login["parent_checkpoint"] == review.REC_CP
    for key in ("parent_job", "parent_receipt", "parent_checkpoint"):
        monkeypatch.setenv(key.upper(), login[key])
    if failure == "parent":
        monkeypatch.setenv("PARENT_JOB", "110748")
    if failure:
        error = {"parent": "parent changed", "scan": "array headers", "training": "training failed",
                 "boundary": "missing first update", "archive": "archive: missing"}[failure]
        with pytest.raises(RuntimeError, match=error):
            job.execute(cell, signed, False)
    else:
        assert job.execute(cell, signed, False)["status"] == "PASSED"
    assert calls == ["dry"] + ([] if failure == "parent" else ["scan"] if failure == "scan" else ["scan","dry","train"])
    archived = job.read(job.archive("C0", 49046)/"phase_receipt.json")
    assert archived == job.read(job.RUNS/"control"/cell/"phase_receipt.json")
    assert archived["status"] == ("FAILED_REQUIRES_REVIEW" if failure else "PASSED")
    if not failure:
        assert job.verify_completed("C0", 49046, signed) == archived
    with pytest.raises(ValueError, match="never retry"):
        job.execute(cell, signed, False)
