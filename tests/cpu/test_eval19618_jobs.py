"""Admission, handoff and accounting of the isolated 19,618 evaluation. Never submits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
from frozen_campaign_support import archive

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import eval19618_jobs as J, eval19618_binding as B, eval19618_plan as P
from release import contrastive_long_sources as S, contrastive_long_readout as R
from release.contrastive_long_binding import git

HISTORY = J.ROOT / P.AREA.parent / "extension_49046_20261216/parents"
SHA = "1" * 40
EVALUATION_COMMIT = "1abef094bd16d945eb3c622a6e882df6931b0cae"


@pytest.fixture(scope="module")
def jobs():
    return P.build()["jobs"]


@pytest.fixture
def evaluation_tree(tmp_path):
    # The plan includes every source file present at release, even unrelated scripts.
    tree = archive(tmp_path, EVALUATION_COMMIT, "src", "scripts", P.PLAN,
                   *P.PROTOCOL, *P.load_history(P.ROOT)["pins"])
    assert (tree / P.PLAN).read_bytes() == (P.ROOT / P.PLAN).read_bytes()
    return tree


@pytest.mark.parametrize("change", ["new_source", "altered_pin"])
def test_frozen_plan_rejects_drift(evaluation_tree, change):
    plan = P.verify(evaluation_tree)
    if change == "new_source":
        (evaluation_tree / "scripts/release/ce19_cpu_recovery.py").write_text("# later addition\n")
    else:
        plan["sources"]["src/wearusfm/model/backbone.py"] = "0" * 64
        (evaluation_tree / P.PLAN).write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="live code differs"):
        P.verify(evaluation_tree)


def test_frozen_plan_rejects_live_sources():
    with pytest.raises(ValueError, match="live code differs"):
        P.verify()


def test_frozen_plan_replays_costs_and_orders_pose_first(jobs, evaluation_tree):
    plan = P.verify(evaluation_tree)
    assert plan["jobs"] == jobs
    assert plan["status"] == "REVIEW_REQUIRED" and plan["checkpoint_step"] == 19618
    assert len({c["id"] for c in jobs.values()}) == len(jobs) == 31
    assert set(plan["registered"]) == set(P.PROTOCOL)
    assert plan["which"] == "teacher" and plan["read_before_projection"]
    assert plan["cache_bytes_estimate"] == 16372079436
    assert plan["budget"]["all"]["request"] == {"gpu_h": 8.25, "core_h": 182.933333}
    assert plan["budget"]["all"]["margin"] == {"gpu_h": .9, "core_h": 22.6}
    assert plan["budget"]["all"]["envelope"] == {"gpu_h": 9.15, "core_h": 205.533333}
    assert plan["additional_free_gib"] == {"scratch": 24, "work": 5}
    assert plan["budget"]["pose"]["request"]["gpu_h"] == 3
    assert plan["budget"]["classification"]["request"]["gpu_h"] == 5.25
    assert plan["wall_projections_s"]["3"]["0"] == {"pose-report": 2665, "joint": 23599}
    assert jobs["g1"]["needs"] == ["checkout"]
    assert jobs["pose-report"]["needs"] == [a+"-ridge" for a in P.ARMS]
    for arm in P.ARMS:
        assert jobs[arm+"-pose"]["needs"] == ["g1"]
        assert jobs[arm+"-ridge"]["needs"] == [arm+"-pose"]
        for task in ("p1","p2"):
            assert jobs[arm+"-"+task]["needs"] == ["g1","C0-pose","CN-pose","CR-pose"]
        for shard in P.SHARDS:
            key = arm+"-fit-"+shard
            assert key in jobs["joint"]["needs"] and "pose-report" in jobs[key]["needs"]
    assert all(j["gpu"] in (0, 1) and not any(x in j["id"] for x in ("5000","49046")) for j in jobs.values())
    subprocess.run(["bash","-n",str(evaluation_tree / J.SCRIPT)],check=True)


def test_all_commands_operated_by_claude_and_exactly_capped(jobs):
    for cell, c in jobs.items():
        ids = {k: str(i+10) for i,k in enumerate(c["needs"])}
        args = J.submit_args(jobs, cell, SHA, ids, [])
        assert args[args.index("--agente")+1] == "claude"
        assert "--dopo" not in args and "--no-requeue" in args
        assert float(args[args.index("--gpu-ore")+1]) * 3600 == c["wall_s"]*c["gpu"]
        assert "--time="+J.duration(c["wall_s"]) in args
        assert f"--cpus-per-task={c['cpu']}" in args and f"--mem={c['mem_gib']}G" in args
        if cell == "checkout":
            assert "--time=00:04:00" in args and "CAMPAIGN_SHA="+SHA in args[-1]
        else:
            assert args[-2] == cell and "EXPECTED_SHA="+SHA in args[-4]
            assert dict(e.split("=") for e in args[-1].split(",")) == ids


def _inputs(tmp_path, monkeypatch):
    folder = tmp_path / "imported"
    folder.mkdir()
    raw = (HISTORY / "C0-19618.json").read_bytes()
    # Synthetic stand-ins in tests only. Never write these to the actual campaign.
    monkeypatch.setattr(B, "OBSERVED", {"C0-19618": B.OBSERVED["C0-19618"]})
    for i, arm in enumerate(P.ARMS):
        record = json.loads(raw)
        record.update(cell=arm+"-19618", arm=arm, slurm_job_id=B.JOBS[19618][arm])
        record["observations"]["arm"] = arm
        record["files"]["checkpoint.pt"]["sha256"] = str(i+1) * 64
        (folder / (arm+"-19618.json")).write_bytes(raw if i == 0 else json.dumps(record).encode())
    (folder/"parents.sacct").write_text("".join(B.accounting_line(a,19618)+"\n" for a in P.ARMS))
    return folder


@pytest.mark.parametrize("error", ["missing", "dup", "job", "step", "cell", "status", "review", "error", "profiles",
                                    "O-A", "O-C", "pin", "sacct", "sacct_duplicate", "archive"])
def test_no_guessing_or_partial_admission(tmp_path, monkeypatch, error):
    inputs = _inputs(tmp_path, monkeypatch)
    assert len(B.collect(inputs)) == 3
    path = inputs/"CN-19618.json"
    d = J.read(path)
    if error == "missing":
        path.unlink()
    elif error.startswith("sacct"):
        s = inputs/"parents.sacct"
        s.write_text(s.read_text()*2 if error.endswith("duplicate") else s.read_text().replace("COMPLETED","RUNNING"))
    elif error == "archive":
        path = inputs/"C0-19618.json"
        path.write_bytes(path.read_bytes()+b"\n")
    else:
        if error == "dup":
            d["files"]["checkpoint.pt"] = J.read(inputs/"C0-19618.json")["files"]["checkpoint.pt"]
        elif error == "pin":
            d["files"]["summary.json"]["sha256"] = "placeholder"
        elif error == "review":
            d["binding"]["review_commit"] = SHA
        elif error == "error":
            d["errors"] = ["STOP"]
        elif error == "O-A":
            d["observations"]["O-A"]["status"] = "FAILED_REQUIRES_REVIEW"
        elif error in ("profiles","O-C"):
            d["observations"][error] = {}
        else:
            d[{"job":"slurm_job_id","step":"endpoint"}.get(error,error)] = "wrong"
        path.write_text(json.dumps(d))
    with pytest.raises((ValueError, FileNotFoundError)):
        B.block(J.ROOT, SHA, B.collect(inputs))


def test_review_offline_proof_and_only_child(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, monkeypatch)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "science")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    (root/P.AREA).mkdir(parents=True)
    (root/P.PLAN).write_bytes((J.ROOT/P.PLAN).read_bytes())
    monkeypatch.setattr(B, "verify", lambda path: J.read(path/P.PLAN))
    git(root, "add", ".")
    git(root, "commit", "-qm", "candidate")
    candidate = git(root, "rev-parse", "HEAD").decode().strip()
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        B.require_binding(root)
    git(root, "checkout", "-qb", "review")
    source = root / B.REVIEW
    source.parent.mkdir(parents=True)
    decision = B.block(root,candidate,B.collect(inputs))
    source.write_text(chr(96)*3+"contrastive-eval19618-review\n"+json.dumps(decision)+"\n"+chr(96)*3+"\n")
    git(root,"add",".")
    git(root,"commit","-qm","review")
    reviewer = git(root,"rev-parse","HEAD").decode().strip()
    git(root,"update-ref",B.gitproof.REVIEW_REF,reviewer)
    git(root,"checkout","-q","science")
    target = inputs/"CN-19618.json"
    saved = target.read_bytes()
    target.write_bytes(saved+b"\n")
    with pytest.raises(ValueError,match="unique matching review"):
        B.bind(reviewer,inputs,root)
    target.write_bytes(saved)
    B.bind(reviewer,inputs,root)
    git(root,"add",".")
    git(root,"commit","-qm","binding")
    git(root,"update-ref","-d",B.gitproof.REVIEW_REF)
    assert B.require_binding(root)["parents"] == decision["parents"]
    git(root,"commit","--allow-empty","-qm","unreviewed")
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        B.require_binding(root)


def test_g1_authenticates_both_archived_phases_with_real_training_serializer(tmp_path,monkeypatch):
    import contrastive_prepare
    history = {p.stem: J.read(p) for p in HISTORY.glob("*.json")}
    for name, row in history.items():
        assert B.parent_pin(row["arm"],row["endpoint"],(HISTORY/(name+".json")).read_bytes())["receipt"] == B.OBSERVED[name]
    archive = tmp_path/"WORK"
    monkeypatch.setattr(J.training,"ARCHIVE",archive)
    monkeypatch.setattr(contrastive_prepare,"source_digest",lambda:S.RELEASE_SOURCE)
    monkeypatch.setattr(B,"OBSERVED",{})
    def prior(out,folder,arm,binding):
        files = history[arm+"-5000"]["files"]
        return {"resume_checkpoint_sha256":files["checkpoint.pt"]["sha256"],
                "resume_summary_sha256":files["summary.json"]["sha256"]}
    monkeypatch.setattr(J.training,"first_phase_pins",prior)
    parents, rows, observed = {}, [], {}
    for step in (5000,19618):
        for arm in P.ARMS:
            key = f"{arm}-{step}"
            folder = archive/arm/str(step)
            folder.mkdir(parents=True)
            J.training.cell_files(key,B.PREVIOUS,folder,folder)
            release = J.read(folder/"release.json")
            assert "endpoint" not in release and release["phase"] == ("initial" if step == 5000 else "resume")
            if key in history:
                assert J.identity(folder/"release.json") == history[key]["files"]["release.json"]
            if step == 19618:
                release.update(resume_checkpoint_sha256=P.sha(folder.parent/"5000/checkpoint.pt"),
                               resume_summary_sha256=P.sha(folder.parent/"5000/summary.json"))
                (folder/"release.json").write_text(json.dumps(release))
            (folder/"config.json").write_bytes((folder/f"{arm}.{step}.config.json").read_bytes())
            for name in ("summary.json","checkpoint.pt","metrics.jsonl"):
                (folder/name).write_text(key+name)
            rec = J.read(HISTORY/f"C0-{step}.json")
            rec.update(cell=key,arm=arm,slurm_job_id=B.JOBS[step][arm],files={p.name:J.identity(p) for p in folder.iterdir()})
            rec["observations"]["arm"] = arm
            observed[key] = rec["observations"]
            J.write(folder/"phase_receipt.json",rec)
            rows.append(B.accounting_line(arm,step))
            if step == 19618:
                parents[arm] = B.parent_pin(arm,step,(folder/"phase_receipt.json").read_bytes())
    checked = []
    monkeypatch.setattr(J,"sacct",lambda ids:rows)
    monkeypatch.setattr(R,"verify_recorded_phase",lambda folder,arm,step,src:observed[f"{arm}-{step}"])
    monkeypatch.setattr(J.training,"checked_checkpoint",lambda out,arm,step,rel:checked.append((arm,step)))
    signed = {"parents":parents}
    J.validate_g1(signed,tmp_path/"good")
    assert checked == [(a,19618) for a in P.ARMS]
    assert len(J.read(tmp_path/"good/g1.json")["verified_archives"]) == 6
    lost = rows.pop()
    with pytest.raises(ValueError,match="sacct"):
        J.validate_g1(signed,tmp_path/"bad")
    rows.append(lost)
    with pytest.raises(ValueError,match="not bound"):
        J.validate_g1({"parents":dict(parents,CN=parents["CR"])},tmp_path/"bad")
    (archive/"CR/5000/checkpoint.pt").write_text("damage")
    with pytest.raises(ValueError,match="altered archive"):
        J.validate_g1(signed,tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


@pytest.mark.parametrize("cell,prior,allowed", [("g1","checkout",False), ("CN-pose","g1",False),
          ("CN-p1","CR-pose",False),("C0-ridge","C0-pose",True),("pose-report","CN-ridge",True),
          ("CN-fit-db3","pose-report",False), ("CN-fit-db3","CN-p1",True),("joint","CR-fit-p2",True)])
def test_dependencies_and_ledger(tmp_path,jobs,cell,prior,allowed):
    ids = {k:str(i+1) for i,k in enumerate(jobs[cell]["needs"])}
    rows = []
    for key,number in ids.items():
        name = jobs[key]["id"]
        folder = tmp_path/name
        folder.mkdir()
        J.write(folder/"state.json",dict(id=name,campagna=P.CAMPAIGN,codice_sha=SHA,stato="sottomesso",job_slurm=int(number)))
        rows.append(f"{number}|{name}|COMPLETED|0:0")
    assert ids == J.ledger_ids(jobs,cell,{"deployment":SHA},tmp_path)
    snapshot = tmp_path/"snapshot"
    snapshot.write_text("\n".join(rows))
    assert J.active_dependencies(jobs,cell,ids,snapshot) == []
    target = jobs[prior]["id"]
    snapshot.write_text(snapshot.read_text().replace(target+"|COMPLETED",target+"|RUNNING"))
    if allowed:
        after = J.active_dependencies(jobs,cell,ids,snapshot)
        assert after == [target]
        args = J.submit_args(jobs,cell,SHA,ids,after)
        assert args[args.index("--dopo")+1] == target and "--kill-on-invalid-dep=yes" in args
    else:
        with pytest.raises(ValueError,match="not accepted"):
            J.active_dependencies(jobs,cell,ids,snapshot)
    snapshot.write_text(snapshot.read_text().replace("RUNNING","FAILED"))
    with pytest.raises(ValueError,match="not accepted"):
        J.active_dependencies(jobs,cell,ids,snapshot)
    os.utime(snapshot,(time.time()-400,)*2)
    with pytest.raises(ValueError,match="refresh"):
        J.active_dependencies(jobs,cell,ids,snapshot)
    (tmp_path/jobs[cell]["id"]).mkdir()
    with pytest.raises(ValueError,match="already present"):
        J.ledger_ids(jobs,cell,{"deployment":SHA},tmp_path)


def allocation(spec):
    return (f"JobId=101 JobName={spec['id']} NumNodes=1 NumCPUs={spec['cpu']} Partition={spec['partition']} "
            f"TimeLimit={J.duration(spec['wall_s'])} QOS=normal AllocTRES=cpu={spec['cpu']},mem={spec['mem_gib']}G"
            + (",gres/gpu=1" if spec["gpu"] else ""))


@pytest.mark.parametrize("cell", ["g1","C0-pose","CN-ridge","CR-fit-db3","joint"])
def test_allocation_guard(jobs,cell,monkeypatch):
    spec = jobs[cell]
    info = allocation(spec)
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        monkeypatch.setenv(var,str(1 if spec["gpu"] else spec["cpu"]))
    J.check_allocation(spec,"101",info)
    for bad in (info.replace("TimeLimit=", "TimeLimit=1-"),info.replace("mem=","mem=9"), info.replace("JobId=101","JobId=10")):
        with pytest.raises(ValueError,match="foreign SLURM"):
            J.check_allocation(spec,"101",bad)
    monkeypatch.setenv("MKL_NUM_THREADS","32")
    with pytest.raises(ValueError,match="numerical thread"):
        J.check_allocation(spec,"101",info)


@pytest.mark.parametrize("fails",[True,False])
def test_execution_receipts_and_no_duplicates(tmp_path,jobs,monkeypatch,fails):
    monkeypatch.setattr(J,"RESULTS",tmp_path/"results")
    monkeypatch.setattr(J,"CACHES",tmp_path/"caches")
    monkeypatch.setenv("SLURM_JOB_ID","101")
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        monkeypatch.setenv(var,"2")
    monkeypatch.setattr(J.subprocess,"check_output",lambda *a,**kw:allocation(jobs["g1"]))
    monkeypatch.setattr(J,"sacct",lambda numbers:[f"100|{jobs['checkout']['id']}|COMPLETED|0:0"])
    signed = {"deployment":SHA,"parents":{a:{"checkpoint.pt":str(i)*64} for i,a in enumerate(P.ARMS)}}
    def fake_gate(sig,out):
        if fails:
            raise ValueError("archive invalid")
        out.mkdir(parents=True)
        J.write(out/"g1.json",{"status":"PASSED","parents":sig["parents"]})
    monkeypatch.setattr(J,"validate_g1",fake_gate)
    if fails:
        with pytest.raises(ValueError,match="archive invalid"):
            J.execute(jobs,"g1",signed,{"checkout":"100"})
        assert (J.control("g1")/"failed.json").exists() and not (J.control("g1")/"passed.json").exists()
    else:
        J.execute(jobs,"g1",signed,{"checkout":"100"})
        monkeypatch.setattr(J,"sacct",lambda numbers:[f"101|{jobs['g1']['id']}|COMPLETED|0:0"])
        assert "g1" in J.dependencies(jobs,"C0-pose",signed,{"g1":"101"})
        (J.RESULTS/"analysis/g1/g1.json").write_text("{}")
        with pytest.raises(ValueError,match="changed products"):
            J.dependencies(jobs,"C0-pose",signed,{"g1":"101"})
    with pytest.raises(ValueError,match="no retry"):
        J.execute(jobs,"g1",signed,{"checkout":"100"})
