"""Exercise the actual six-cell plan, no submission and no GPU allocation."""
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import contrastive_long_jobs as J
from release import contrastive_long_readout as readout

SHA = "7" * 40
BINDING = {"review_commit": "6" * 40, "reviewed_commit": "5" * 40, "deployment_commit": SHA}


def test_complete_signed_matrix():
    assert J.CELLS == ("C0-5000", "C0-19618", "CN-5000", "CN-19618", "CR-5000", "CR-19618")
    assert [J.allocation(c) for c in J.CELLS] == [10500, 29400, 10200, 29100, 10200, 28500]
    assert sum(J.allocation(c) for c in J.CELLS) * 4 / 3600 == 131
    assert (sum(J.allocation(c) for c in J.CELLS) * 32 + 240 * 4) / 3600 == pytest.approx(1048.266667)
    args = J.submit_arguments("checkout", SHA, [])
    assert f"--output={J.SCRATCH}/wearusfm_runs/%x_%j.out" in args
    assert f"--error={J.SCRATCH}/wearusfm_runs/%x_%j.err" in args
    assert "--script-stdin" in args and "--cpus-per-task=4" in args and "--time=00:04:00" in args
    for cell in J.CELLS:
        arm, endpoint = J.split(cell)
        args = J.submit_arguments(cell, SHA, [])
        assert args[-1] == cell and J.job_id(cell) in args and "claude" in args
        assert "--time=" + J.duration(J.allocation(cell)) in args and "--gres=gpu:4" in args
        assert float(args[args.index("--gpu-ore") + 1]) == J.allocation(cell) * 4 / 3600
        assert J.parent_cell(cell) == ("checkout" if endpoint == 5000 else arm + "-5000")
        assert "TORCH_DIST_INIT_BARRIER=1" in args[-3] and SHA in args[-3]
    assert "scontrol" in Path(J.__file__).read_text()
    subprocess.run(["bash", "-n", str(ROOT / "scripts/slurm/contrastive_long_training.sbatch")], check=True)


def test_no_review_no_render(tmp_path, monkeypatch):
    def missing():
        raise ValueError("binding missing")
    monkeypatch.setattr(J, "require_binding", missing)
    with pytest.raises(ValueError, match="binding"):
        J.prepared_command("checkout", SHA, None)
    monkeypatch.setattr(J, "require_binding", lambda: BINDING)
    with pytest.raises(ValueError, match="deployment SHA"):
        J.prepared_command("checkout", "0" * 40, None)


def test_exact_prerequisite_then_no_implicit_retry(tmp_path):
    cell = "CR-19618"
    logical = J.job_id("CR-5000")
    previous = tmp_path / logical
    previous.mkdir()
    J.write(previous / "state.json", {"id": logical, "campagna": J.CAMPAIGN, "stato": "sottomesso",
                                      "codice_sha": SHA, "job_slurm": 12345})
    sacct = tmp_path / "receipt"
    for state, exitcode, expected in (("RUNNING", "0:0", ["--dopo", logical]), ("COMPLETED", "0:0", [])):
        sacct.write_text(f"12345|{logical}|{state}|{exitcode}\n")
        assert J.dependencies(cell, SHA, sacct, tmp_path) == expected
    for raw, error in ((f"12345|{logical}|FAILED|1:0", "successfully"), (f"12345|{logical}|COMPLETED|1:0", "successfully"),
                       (f"1000|{logical}|RUNNING|0:0", "exactly"), ("truncated", "exactly")):
        sacct.write_text(raw)
        with pytest.raises(ValueError, match=error):
            J.dependencies(cell, SHA, sacct, tmp_path)
    stale = time.time() - 301
    os.utime(sacct, (stale, stale))
    with pytest.raises(ValueError, match="refresh"):
        J.dependencies(cell, SHA, sacct, tmp_path)
    (tmp_path / J.job_id(cell)).mkdir()
    with pytest.raises(ValueError, match="already used"):
        J.dependencies(cell, SHA, sacct, tmp_path)


def test_wall_and_tres_must_match_cell():
    base = ("JobId=332 JobName=CONTRAST-LONG-CN-5000-20261203 QOS=normal Partition=boost_usr_prod "
            "NumNodes=1 NumCPUs=32 TimeLimit=02:50:00 AllocTRES=cpu=32,mem=240G,node=1,gres/gpu=4")
    J.checked_allocation("CN-5000", base, "332")
    for before, after in (("02:50", "08:05"), ("332", "333"), ("CN-5000", "CR-5000"), ("normal", "dbg"),
                          ("NumNodes=1", "NumNodes=2"), ("240G", "480G"), ("gpu=4", "gpu=1")):
        with pytest.raises(ValueError, match="allocation differs"):
            J.checked_allocation("CN-5000", base.replace(before, after), "332")


def raw_endpoint(tmp_path):
    out = tmp_path / "scratch" / "runs" / "CN"
    out.mkdir(parents=True)
    for name in ("config.json", "summary.json", "metrics.jsonl", "checkpoint.pt",
                 *(f"numeric_profile.rank{r}.json" for r in range(4)),
                 *(f"ddp_layout.step0005000.rank{r}.json" for r in range(4))):
        (out / name).write_bytes((name + "\n").encode() * 4)
    ctrl = tmp_path / "scratch/control/CN-5000"
    ctrl.mkdir(parents=True)
    (ctrl / "release.json").write_text("{}")
    return out, ctrl, tmp_path / "work" / "CN" / "5000"


def test_first_phase_archive_stays_immutable_and_binds_resume(tmp_path, monkeypatch):
    state = {"account": "COMPLETED|0:0", "readout": {"O-B": "verified"}}
    monkeypatch.setattr(J, "RUNS", tmp_path / "scratch")
    monkeypatch.setenv("SLURM_JOB_ID", "501")
    monkeypatch.setattr(J.subprocess, "check_output",
                        lambda *a, **k: f"501|{J.job_id('CN-5000')}|{state['account']}")
    monkeypatch.setattr(readout, "verify_phase", lambda *a: state["readout"])
    out, ctrl, archives = raw_endpoint(tmp_path)
    record = J.preserve("CN-5000", BINDING, out, ctrl, archives, [], {"O-B": "verified"})
    assert record["status"] == "PASSED"
    assert J.identity(ctrl / "phase_receipt.json") == J.identity(archives / "phase_receipt.json")
    assert J.first_phase_pins(out, archives, "CN", BINDING)["resume_checkpoint_sha256"] == J.identity(out / "checkpoint.pt")["sha256"]
    with pytest.raises(ValueError, match="successful first-phase"):
        J.first_phase_pins(out, archives, "C0", BINDING)
    state["account"] = "FAILED|1:0"
    with pytest.raises(ValueError, match="COMPLETED 0:0"):
        J.first_phase_pins(out, archives, "CN", BINDING)
    state["account"] = "COMPLETED|0:0"
    state["readout"] = {"O-B": "amended"}
    with pytest.raises(ValueError, match="independent reread"):
        J.first_phase_pins(out, archives, "CN", BINDING)
    state["readout"] = {"O-B": "verified"}
    (out / "config.json").write_bytes(b"continuation config")
    assert (archives / "config.json").read_bytes() != (out / "config.json").read_bytes()
    with pytest.raises(ValueError, match="config.json"):
        J.first_phase_pins(out, archives, "CN", BINDING)


def test_failed_training_and_endpoint_have_durable_evidence(tmp_path):
    out, ctrl, archive = raw_endpoint(tmp_path)
    errors = ["trainer/preparation: non-zero return code", "endpoint: missing rank"]
    record = J.preserve("CN-5000", BINDING, out, ctrl, archive, errors, {})
    assert record["errors"] == errors and len(errors) == 2 and record["status"] == "FAILED_REQUIRES_REVIEW"
    for name in ("phase_receipt.json", "config.json", "ddp_layout.step0005000.rank3.json", "checkpoint.pt"):
        assert (archive / name).is_file()
    with pytest.raises(ValueError, match="no successful"):
        J.first_phase_pins(out, archive, "CN", BINDING)


def test_materialize_six_frozen_release_commands(tmp_path, monkeypatch):
    from contrastive_prepare import source_digest

    monkeypatch.setattr(J, "first_phase_pins", lambda *_: {"resume_checkpoint_sha256": "1" * 64, "resume_summary_sha256": "2" * 64})
    for cell in J.CELLS:
        arm, step = J.split(cell)
        ctrl = tmp_path / cell
        ctrl.mkdir()
        args = J.cell_files(cell, BINDING, ctrl, tmp_path / "out" / arm)
        s = J.read(ctrl / "release.json")
        raw = Path(args[args.index("--config") + 1]).read_bytes()
        assert s["arm"] == json.loads(raw)["contrastive"]["arm"] == arm
        assert s["source_sha256"] == source_digest()
        assert json.loads(raw)["max_steps"] == step
        assert s["config_sha256"] == hashlib.sha256(raw).hexdigest()
        assert s["time_limit_s"] == J.allocation(cell) - 300 == int(args[args.index("--time-limit-s") + 1])
        assert ("resume_checkpoint_sha256" in s) == (step == 19618)
        assert args.count("--benchmark-summary") == 3 and args.count("--root") == 2
        for key in ("--calibration-report", "--calibration-run-dir", "--cohort", "--measured-budget"):
            assert Path(args[args.index(key) + 1]).exists()


def test_controller_uses_archive_before_continuation_and_keeps_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "CHECKOUT", J.ROOT)
    monkeypatch.setattr(J, "RUNS", tmp_path / "scratch")
    monkeypatch.setattr(J, "ARCHIVE", tmp_path / "durable")
    monkeypatch.setattr(J, "require_binding", lambda: BINDING)
    monkeypatch.setenv("EXPECTED_SHA", SHA)
    monkeypatch.setenv("SLURM_JOB_ID", "501")
    current = {"cell": "CN-5000"}
    calls = []

    def info(args, **kw):
        if args[0] == "sacct":
            assert args == ["sacct", "-X", "-n", "-P", "-j", "501", "-o", "JobIDRaw,JobName,State,ExitCode"]
            return f"501|{J.job_id('CN-5000')}|COMPLETED|0:0"
        assert args == ["scontrol", "show", "job", "-o", "501"]
        c = current["cell"]
        return (f"JobId=501 JobName={J.job_id(c)} QOS=normal Partition=boost_usr_prod NumNodes=1 "
                f"NumCPUs=32 TimeLimit={J.duration(J.allocation(c))} AllocTRES=mem=240G,gres/gpu=4")

    def simulate_train(args, check):
        assert check
        cfg = J.read(Path(args[args.index("--config") + 1]))
        step = cfg["max_steps"]
        out = Path(args[args.index("--out-dir") + 1])
        if "--validate-only" in args:
            calls.append(("validation", step))
            return
        assert args[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4"]
        calls.append(("training", step))
        if step == 19618:
            signal.raise_signal(signal.SIGUSR1)
            assert J.read(J.ARCHIVE / "CN/5000/phase_receipt.json")["status"] == "PASSED"
            (out / "ddp_resume_warmup.step0005001.rank1.json").write_text('{"failure":"neutrality"}')
            raise subprocess.CalledProcessError(1, args[:5])
        out.mkdir(parents=True)
        for name in ("config.json", "summary.json", "metrics.jsonl", "checkpoint.pt",
                     *(f"numeric_profile.rank{r}.json" for r in range(4)),
                     *(f"ddp_layout.step0005000.rank{r}.json" for r in range(4))):
            (out / name).write_bytes(name.encode())

    def observe(out, arm, step):
        if step == 19618:
            raise ValueError("two warmup reasons in rank receipt")
        return {"O-B": "fixture"}

    monkeypatch.setattr(J.subprocess, "check_output", info)
    monkeypatch.setattr(J.subprocess, "run", simulate_train)
    monkeypatch.setattr(readout, "verify_phase", observe)
    monkeypatch.setattr(J, "checked_checkpoint", lambda *args: None)
    J.execute("CN-5000", validate_only=True)
    assert not J.ARCHIVE.exists() and not J.RUNS.exists()
    J.execute("CN-5000", validate_only=False)
    current["cell"] = "CN-19618"
    with pytest.raises(RuntimeError, match="two warmup reasons"):
        J.execute("CN-19618", validate_only=False)
    receipt = J.read(J.ARCHIVE / "CN/19618/phase_receipt.json")
    assert len(receipt["errors"]) == 2 and "ddp_resume_warmup.step0005001.rank1.json" in receipt["files"]
    assert receipt["slurm_walltime_notice"] is True and receipt["archive_copy_verify_s"] >= 0
    assert J.read(J.ARCHIVE / "CN/5000/phase_receipt.json")["status"] == "PASSED"
    assert calls == [("validation", 5000), ("validation", 5000), ("training", 5000),
                     ("validation", 19618), ("training", 19618)]
    with pytest.raises(ValueError, match="existing phase"):
        J.execute("CN-19618", validate_only=False)
