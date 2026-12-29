"""DELTA19 offline tests. No real review, SLURM invocation or signal data."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from delta19 import extract, jobs as j, launch as l
from backbone_delta_train import phase_config

CODE = "c" * 40
REVIEW = "a" * 40


def test_frozen_recipe_and_original_ce19_provenance():
    x = extract.x
    assert x.R.config_to_dict(phase_config("train-start")) == extract.recipe()
    assert x.R.config_to_dict(x.config_from_dict(extract.recipe())) == extract.recipe()
    metadata = j.CE19 / "control/C0-pose/metadata"
    c0 = j.read(metadata / "receipt.json")
    assert all(c0[k] == v for k, v in x._identity("C0", "pose", j.C0_SHA, j.C0_CODE).items())
    assert c0["benchmark"] == x._projection("pose", c0["benchmark"]["records"], c0["benchmark"]["elapsed_s"], 3600)
    for k, ref in x._references("pose").items():
        pp = j.read(metadata / Path(c0["outputs"][k]["provenance_path"]).name)
        assert all(pp[key] == v for key, v in x._details(ref, "pose", j.C0 / "checkpoint.pt", j.C0_CODE).items())
    j.pinned(j.EVIDENCE / "restart_20261226/train_start_receipt.json", j.DELTA_PHASE)
    j.pinned(j.ROOT / "results/infra/contrastive_targets_20261118/extension_49046_20261216/parents/C0-19618.json", j.C0_PHASE)
    assert c0["checkpoint_guard"]["teacher_sha256"]


def test_budget_and_timing():
    matrix = l.matrix()
    assert len(matrix["jobs"]) == 5 and matrix["gpu_hours"] == 2
    assert matrix["cpu_hours"] == pytest.approx(24+4/15)
    records = j.read(j.CE19 / "control/C0-pose/metadata/benchmark.json")["records"]
    assert extract.projection(records, 200)["passed"]
    assert not extract.projection(records, 2000)["passed"]
    slow = deepcopy(records)
    slow[0]["seconds"] *= 2
    with pytest.raises(ValueError):
        extract.projection(slow, 51)
    records[0]["input"] = {}
    with pytest.raises(ValueError):
        extract.projection(records, 51)


def test_parent_and_tamper(tmp_path):
    payload = tmp_path / "checkpoint.pt"
    payload.write_bytes(b"fixture")
    p = tmp_path / "phase_receipt.json"
    rec = dict(arm="DELTA", endpoint=19618, slurm_job_id="11", status="PASSED", errors=[],
               files={"checkpoint.pt": j.identity(payload)})
    j.write(p, rec)
    args = (tmp_path, "DELTA", "11", j.identity(p)["sha256"], j.identity(payload)["sha256"])
    assert j.check_parent(*args) == rec
    with pytest.raises(ValueError):
        j.check_parent(*args[:-1], j.C0_SHA)
    payload.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        j.check_parent(*args)
    p.write_text("{}")
    with pytest.raises(ValueError):
        j.check_parent(*args)


@pytest.mark.parametrize("cell", j.JOBS)
def test_render_guards_and_exact_resources(cell, tmp_path):
    root, snapshot = tmp_path / "ledger", tmp_path / "snapshot"
    root.mkdir()
    parent = j.JOBS[cell]["parent"]
    key = parent
    num = 1
    while key:
        name = j.JOBS[key]["id"]
        (root / name).mkdir()
        j.write(root / name / "state.json", dict(job_slurm=str(num), id=name, agente="gpt", campagna=j.CAMPAIGN,
                codice_sha=CODE, stato="sottomesso", sbatch=[f"--export=ALL,DELTA19_REVIEW={REVIEW}"]))
        num += 1
        key = j.JOBS[key]["parent"]
    ids = l.parents(root, cell, CODE, REVIEW)
    if parent:
        with pytest.raises(ValueError):
            l.parents(root, cell, CODE, "f"*40)
    lines = [f"{i}|{name}|COMPLETED|0:0" for i, name in ids.items()]
    snapshot.write_text("\n".join(lines))
    assert l.accounting(ids, cell, snapshot) == []
    active = []
    lines[0] = lines[0].replace("COMPLETED", "RUNNING")
    snapshot.write_text("\n".join(lines))
    if cell in ("paired", "ridge"):
        active = l.accounting(ids, cell, snapshot)
        assert active == ["DELTA19-extract-20261229"]
    else:
        with pytest.raises(ValueError):
            l.accounting(ids, cell, snapshot)
    args = l.render_args(cell, CODE, REVIEW, ids, active)
    assert ("--dopo" in args) == bool(active)
    assert ("--kill-on-invalid-dep=yes" in args) == bool(active)
    assert ("--gres=gpu:1" in args) == (cell == "extract")
    assert "--no-requeue" in args and j.JOBS[cell]["id"] in args
    assert args[:2] == ["python3", "scripts/submit_job.py"]
    assert any("EXPECTED_SHA="+CODE in a for a in args)
    assert any("DELTA19_REVIEW="+REVIEW in a for a in args)
    for bad in (lines[1:], lines+lines[:1], [lines[0].replace("RUNNING", "TIMEOUT")]+lines[1:]):
        snapshot.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            l.accounting(ids, cell, snapshot)
    (root / j.JOBS[cell]["id"]).symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError):
        l.parents(root, cell, CODE, REVIEW)


def test_preparation_fails_before_invocation_on_missing_review(monkeypatch):
    def veto(*a):
        raise ValueError("review missing")
    monkeypatch.setattr(l, "release", veto)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: pytest.fail("unexpected preparer"))
    with pytest.raises(ValueError, match="review missing"):
        l.prepare(SimpleNamespace(action="command", cell="checkout", sha=CODE, review=REVIEW))


def test_review_exactly_once_and_immutable(monkeypatch):
    monkeypatch.setattr(l, "check_review", lambda sha, ref: None)
    for text, accept in [("APPROVED "+CODE, True), ("APPROVED "+REVIEW, False),
                         (("APPROVED "+CODE+"\n")*2, False), ("", False)]:
        def reply(argv, **kwargs):
            return {"rev-parse": CODE, "show": text, "status": b""}[argv[1]]
        monkeypatch.setattr(subprocess, "check_output", reply)
        if accept:
            l.release(CODE, REVIEW)
        else:
            with pytest.raises(ValueError):
                l.release(CODE, REVIEW)


def test_stale_snapshot(tmp_path):
    p = tmp_path / "snap"
    p.write_text("1|t|COMPLETED|0:0")
    then = time.time()-302
    os.utime(p, (then, then))
    with pytest.raises(ValueError):
        l.accounting({"1":"t"}, "verify", p)


def test_consumer_rejects_nonmatching_artifact_and_parent(monkeypatch, tmp_path):
    root = tmp_path / "extract"
    out = root / "out"
    out.mkdir(parents=True)
    (out / "val.npz").write_bytes(b"fixture")
    j.write(root / "passed.json", dict(cell="extract", job="42", code=CODE, review=REVIEW,
                                        spec=j.JOBS["extract"], status="PASSED", files=j.prior.inventory(out)))
    parent = ("extract", "42", CODE, REVIEW)
    monkeypatch.setattr(j, "DEST", tmp_path)
    monkeypatch.setattr(j.prior, "sacct", lambda ids: ["42|DELTA19-extract-20261229|COMPLETED|0:0"])
    j.previous(*parent)
    with pytest.raises(ValueError):
        j.previous(*parent[:-1], CODE)
    (out / "val.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        j.previous(*parent)


def test_gate_failures_not_passed(monkeypatch, tmp_path):
    monkeypatch.setattr(j, "CHECKOUT", j.ROOT)
    monkeypatch.setattr(j, "DEST", tmp_path)
    for k, v in dict(WEARUSFM_CODE_SHA=CODE, EXPECTED_SHA=CODE, DELTA19_REVIEW=REVIEW, SLURM_JOB_ID="3").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(j.prior, "check_allocation", lambda *a: None)
    monkeypatch.setattr(j, "previous", lambda *a: None)
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=100*2**30))
    def fail():
        raise ValueError("missing data")
    monkeypatch.setattr(j, "verify", fail)
    with pytest.raises(ValueError, match="missing data"):
        j.execute("verify", "2")
    assert (tmp_path / "verify/failed.json").exists()
    assert not (tmp_path / "verify/passed.json").exists()
    with pytest.raises(FileExistsError):
        j.execute("verify", "2")


def test_public_plan_matches_code_and_evidence():
    sheet = j.read(j.EVIDENCE / "evaluation_19618_20261229/plan.json")
    assert all(sheet[k] == v for k, v in l.matrix().items())
    assert sheet["step"] == 19618 and sheet["descriptive_only"] and not sheet["train_backbone"]
    assert sheet["review"]["path"] == l.REVIEW
    c, d = (sheet["sources"][name] for name in ("C0", "DELTA"))
    assert [c["checkpoint_sha256"], d["checkpoint_sha256"]] == [j.C0_SHA, j.DELTA_SHA]
    assert [c["phase_sha256"], d["phase_sha256"]] == [j.C0_PHASE, j.DELTA_PHASE]
    assert set(j.HISTORY) == {c["train_job"], c["pose_job"], c["ridge_job"], d["train_job"]}
    products = j.read(j.CE19 / "products.json")
    assert c["val_sha256"] == products["C0-pose"]["val.npz"]
    assert c["ridge_report_sha256"] == products["C0-ridge"]["report.json"]
    costs = sheet["estimates"]
    assert costs["serial_limit_minutes"] == sum(s["wall_s"] for s in j.JOBS.values())/60
    assert costs["parallel_limit_minutes"] == costs["serial_limit_minutes"] - j.JOBS["ridge"]["wall_s"]/60
    assert costs["expected_cpu_hours"] == sum(j.JOBS[k]["cpu"]*v for k, v in costs["estimated_minutes"].items())/60
    store = sheet["storage"]
    free = (store["quota_kib"] - store["used_kib"] + sum(store["already_in_use_kib"].values())) / 2**20
    assert free - sum(store["reservation_gib"].values()) == store["remaining_gib"] > 40


def test_history_and_reader_versions_before_ridge():
    from delta19 import ridge
    old, refs = ridge.P.history()
    assert ridge.Q.source_hashes() == old["runtime"]["sources"]
    c0, _ = ridge._control(old, refs)
    assert c0["fit"]["n_users"] == 40
    ref = extract.x._references("pose")
    assert [[v[k] for k in ("n_users", "n_recordings", "n_windows")] for v in
            (ref["train"], ref["val"])] == [[40, 200, 1907], [15, 1950, 18548]]
