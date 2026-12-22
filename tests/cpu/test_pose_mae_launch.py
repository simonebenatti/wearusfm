"""Exercise the blocked CPU plan without invoking the preparer or submitter."""
import json
from pathlib import Path
import subprocess

import pytest

from scripts.pose_mae import launch


SHA = "e" * 40
ANALYSIS = Path("scripts/slurm/pose_mae.sbatch")
CHECKOUT = Path("scripts/slurm/campaign_checkout.sbatch")


def _plan():
    return json.loads((launch.REPO / launch.PLAN).read_bytes())


def test_cpu_plan_pending_review_and_approval(tmp_path, monkeypatch):
    plan = _plan()
    assert plan["status"] in {"blocked", "released"}
    assert plan["release_requires"] == ["claude2_review", "simone_go"]
    assert sum(j["cpus"] * j["minutes"] for j in plan["stages"].values()) == 50
    blocked = tmp_path / "blocked.json"
    blocked.write_text(json.dumps(dict(plan, status="blocked")))
    monkeypatch.setattr(launch, "PLAN", blocked)
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *a, **k: pytest.fail("unreleased"))
    for stage in plan["stages"]:
        with pytest.raises(ValueError, match="blocked"):
            launch.preparer_args(stage, SHA)


@pytest.mark.parametrize("stage,script,cpus,mem,minutes", [
    ("checkout", CHECKOUT, 4, 2, 5),
    ("analysis", ANALYSIS, 1, 12, 30),
])
def test_two_cpu_commands_only(stage, script, cpus, mem, minutes):
    args = launch.command(dict(_plan(), status="released"), stage, SHA)
    assert args[:4] == ["python3", "scripts/submit_job.py", "--id", f"POSEMAE-{stage}-20261221"]
    assert args[args.index("--gpu-ore") + 1] == "0"
    assert args[args.index("--script-stdin") + 1] == str(script)
    assert {"--nodes=1", "--ntasks=1", "--no-requeue", "--partition=lrd_all_serial",
            f"--cpus-per-task={cpus}", f"--mem={mem}G", f"--time={minutes}"} <= set(args)
    assert not any(a.startswith(("--gres", "--gpus", "--dopo-")) for a in args)
    export = next(a for a in args if a.startswith("--export="))
    assert f"CAMPAIGN_SHA={SHA}" in export
    if stage == "checkout":
        assert "--dopo" not in args and "CODE_DIR" not in export
    else:
        assert args[args.index("--dopo") + 1] == "POSEMAE-checkout-20261221"
        assert f"CODE_DIR={launch.WORK}/wearusfm_campaigns/{launch.CAMPAIGN},EXPECTED_SHA={SHA}" in export


def test_changed_plan_or_unknown_release_rejected():
    plan = dict(_plan(), status="released")
    for stage, sha in [("train", SHA), ("checkout", SHA[:8])]:
        with pytest.raises(ValueError, match="full published"):
            launch.command(plan, stage, sha)
    plan["stages"]["analysis"]["after"] = None
    with pytest.raises(ValueError, match="dependencies"):
        launch.command(plan, "analysis", SHA)


def test_check_frozen_blobs_before_preparation(tmp_path, monkeypatch):
    released = dict(_plan(), status="released")
    module = Path("scripts/pose_mae/launch.py")
    blobs = {launch.PLAN: json.dumps(released).encode(), module: b"mock module", ANALYSIS: b"mock script"}
    for path, data in blobs.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    monkeypatch.setattr(launch, "REPO", tmp_path)
    monkeypatch.setattr(launch, "__file__", str(tmp_path / module))

    def fake_show(args, cwd):
        assert cwd == tmp_path and args[:2] == ["git", "show"]
        sha, path = args[2].split(":", 1)
        assert sha == SHA
        return blobs[Path(path)]

    monkeypatch.setattr(launch.subprocess, "check_output", fake_show)
    args = launch.preparer_args("analysis", SHA)
    assert args[:5] == ["python3", str(launch.PREPARER), str(tmp_path), SHA, "--"]
    for path in blobs:
        original = blobs[path]
        blobs[path] = b"unexpected"
        with pytest.raises(ValueError, match="differs from release"):
            launch.preparer_args("analysis", SHA)
        blobs[path] = original


def test_cpu_wrapper_static_only():
    path = launch.REPO / ANALYSIS
    subprocess.run(["bash", "-n", str(path)], check=True)
    body = path.read_text()
    assert body.index("code_dir_setup") < body.index("check_release") < body.index("exec python3")
    assert "--frozen --out " in body and "SLURM_RESTART_COUNT" in body
    assert "sbatch" not in body
