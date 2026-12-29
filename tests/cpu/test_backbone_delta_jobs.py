"""Exercise the release interlocks without contacting an external host."""
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import backbone_delta_jobs as jobs
from release.contrastive_long_jobs import identity, write

SHA = "1" * 40


def gates():
    return {p: dict(status="PASSED", phase=p, steps=jobs.STEPS[p], trainable_tensors=272, peak_memory_gib=20.,
                    seconds_per_step=1.09 if p == "bench-start" else 3.2, initial_sha256="b" * 64,
                    layout_sha256="c" * 64, checkpoint_sha256="a" * 64) for p in jobs.PHASES["bench"]}


def receipt():
    obs = gates()
    return dict(status="PASSED", errors=[], slurm_job_id="11", endpoint=576, slurm_walltime_notice=False,
                binding=dict(deploy=SHA, job=jobs.job_id("bench")),
                observations=dict(gates=obs, estimate=jobs.estimate(obs)),
                files={"checkpoint.pt": {"sha256": "a" * 64}})


def test_budget_uses_long_phase_and_rounds_up():
    r = jobs.estimate(gates())
    assert r["wall_s"] == dict(zip(jobs.PARENT, (240, 3600, 28800, 42600)))
    assert r["train_gpu_hours_est"] == pytest.approx(49046 * 1.09 / 900)
    assert r["reserved_gpu_hours_including_bench"] == pytest.approx((3600 + 28800 + 42600) / 900)


@pytest.mark.parametrize("field,value", [("phase", "train-start"), ("status", "FAILED"), ("seconds_per_step", 1.9),
                                        ("seconds_per_step", float("nan")), ("trainable_tensors", 270),
                                        ("peak_memory_gib", 37), ("initial_sha256", "other"), ("layout_sha256", "other")])
def test_bad_benchmark(field, value):
    data = gates()
    data["bench-start"][field] = value
    with pytest.raises(ValueError):
        jobs.estimate(data)


def test_ledger(tmp_path):
    prior = jobs.job_id("checkout")
    path = tmp_path / prior
    path.mkdir()
    write(path / "state.json", dict(id=prior, codice_sha=SHA, campagna=jobs.CAMPAIGN,
                                    agente="gpt", stato="sottomesso", job_slurm=9))
    acct = tmp_path / "acct"
    for state in ("PENDING|0:0", "COMPLETED|1:0", "TIMEOUT|0:0", "COMPLETED|0:0\n10|other|COMPLETED|0:0"):
        acct.write_text(f"9|{prior}|{state}")
        with pytest.raises(ValueError):
            jobs.prerequisites("bench", SHA, acct, tmp_path)
    acct.write_text(f"9|{prior}|COMPLETED|0:0\n")
    assert jobs.prerequisites("bench", SHA, acct, tmp_path) == "9"
    with pytest.raises(ValueError):
        jobs.prerequisites("bench", "2" * 40, acct, tmp_path)
    os.utime(acct, (time.time() - 301,) * 2)
    with pytest.raises(ValueError):
        jobs.prerequisites("bench", SHA, acct, tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        jobs.prerequisites("checkout", SHA, None, tmp_path)


def test_receipt_digest_and_accounting(tmp_path, monkeypatch):
    bench = tmp_path / "bench"
    bench.mkdir()
    monkeypatch.setattr(jobs, "ARCHIVE", tmp_path)
    path = bench / "phase_receipt.json"
    write(path, receipt())
    monkeypatch.setenv("DELTA_PARENT_ID", "11")
    monkeypatch.setenv("DELTA_RELEASE_SHA", "e" * 64)
    monkeypatch.setenv("DELTA_PARENT_SHA", identity(path)["sha256"])
    budget, parent = jobs.parent_on_cluster("train-start", SHA, tmp_path)
    assert budget == jobs.estimate(gates())
    assert parent["initial_sha256"] == budget["initial_sha256"]
    with pytest.raises(ValueError):
        jobs.checked_receipt(path, "bench", SHA, "999")
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        jobs.parent_on_cluster("train-start", SHA, tmp_path)


def test_snapshot_identity(tmp_path):
    a = dict(step=19618, data_signature="valid", param=torch.ones(5))
    torch.save(a, tmp_path / "checkpoint.pt")
    named = tmp_path / "checkpoint_step0019618.pt"
    torch.save(a, named)
    jobs.check_snapshot(tmp_path, "train-start")
    torch.save({**a, "param": torch.zeros(5)}, named)
    with pytest.raises(ValueError):
        jobs.check_snapshot(tmp_path, "train-start")


def test_render_does_not_execute(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calls = []
    def local(cmd, cwd):
        if cmd[:2] == ["git", "rev-parse"]:
            return b"b" * 40
        if cmd[:2] == ["git", "cat-file"]:
            return ("APPROVED " + SHA).encode()
        if cmd[0] == "git":
            return b""
        assert cmd[:2] == ["python3", jobs.PREPARER]
        calls.append(cmd)
        return b'{"workdir":"here","cmd":"rendered"}'
    monkeypatch.setattr(jobs.subprocess, "check_output", local)
    args = SimpleNamespace(sha=SHA, cell="checkout", accounting=None, receipt=None, review=None)
    with pytest.raises(ValueError, match="Claude 2"):
        jobs.prepare(args)
    assert not calls
    args.review = "a"*40 + ":docs/reviews/verdict.md"
    assert jobs.prepare(args)["cmd"] == "rendered"
    assert len(calls) == 1 and "--script-stdin" in calls[0]
    for cell in jobs.PHASES:
        argv = jobs.arguments(cell, SHA, jobs.CAP[cell], [])
        assert "--no-requeue" in argv and "--gres=gpu:4" in argv
        assert any("EXPECTED_SHA=" + SHA in k for k in argv)
        assert argv[-1] == cell and argv[-2].endswith("/scripts/slurm/backbone_delta.sbatch")


def test_requires_signed_sha(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    monkeypatch.setattr(jobs, "RELEASE", tmp_path / "release.json")
    budget = jobs.estimate(gates())
    write(jobs.RELEASE, dict(deploy=SHA, benchmark_sha256="x", estimate=budget, verdict="APPROVED",
                            review_commit="a"*40, review_path="docs/reviews/verdict.md"))
    for verdict in ("not approved", "APPROVED " + "2"*40, "APPROVED " + SHA):
        def show(cmd, cwd):
            if cmd[:2] == ["git", "rev-parse"]:
                return b"b" * 40
            return jobs.RELEASE.read_bytes() if cmd[-1].startswith("HEAD:") else verdict.encode()
        monkeypatch.setattr(jobs.subprocess, "check_output", show)
        if verdict.endswith(SHA):
            assert jobs.release_binding(SHA, "x", budget) == identity(jobs.RELEASE)["sha256"]
        else:
            with pytest.raises(ValueError):
                jobs.release_binding(SHA, "x", budget)


def test_review_must_be_on_claude_branch_and_still_current(tmp_path, monkeypatch):
    """Local fixture with a simulated origin. No network or real review objects."""
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    tracking = "refs/remotes/origin/claude/scaling-49046-ops-20261123"
    path = "docs/reviews/verdict.md"
    document = tmp_path / path

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path).decode().strip()

    def publish(message):
        git("add", "-A")
        git("commit", "-qm", message)
        git("update-ref", tracking, "HEAD")

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("config", "commit.gpgSign", "false")
    document.parent.mkdir(parents=True)
    approved = "APPROVED " + SHA + "\n"
    document.write_text(approved)
    (tmp_path / "docs/prompt.md").write_text(approved)
    publish("review")
    review = git("rev-parse", "HEAD")
    ref = f"{review}:{path}"
    jobs.check_review(SHA, ref)
    for outside in ("docs/prompt.md", "docs/reviews/../prompt.md", "docs/reviews/", "docs/reviews/file:other"):
        with pytest.raises(ValueError, match="Claude 2"):
            jobs.check_review(SHA, f"{review}:{outside}")
    git("update-ref", "refs/remotes/origin/claude/other", "HEAD")
    git("update-ref", "-d", tracking)
    with pytest.raises(ValueError, match="ancestry"):
        jobs.check_review(SHA, ref)
    (tmp_path / "later").write_text("unrelated change")
    publish("unrelated")
    jobs.check_review(SHA, ref)
    descendant = git("rev-parse", "HEAD")
    git("update-ref", tracking, review)
    with pytest.raises(ValueError, match="ancestry"):
        jobs.check_review(SHA, f"{descendant}:{path}")
    document.write_text(approved + "New restrictions\n")
    publish("change the terms without replacing the approval line")
    with pytest.raises(ValueError, match="changed"):
        jobs.check_review(SHA, ref)
    document.write_text("WITHDRAWN\n")
    publish("withdraw")
    with pytest.raises(ValueError, match="withdrawn"):
        jobs.check_review(SHA, ref)
    document.unlink()
    publish("remove document")
    with pytest.raises(ValueError, match="cannot be verified"):
        jobs.check_review(SHA, ref)
