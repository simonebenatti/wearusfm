import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from real_pose_paired import launch, stage

PLAN = json.loads((ROOT / launch.PLAN).read_text())


def test_launch_limits_unique_ids_and_afterok():
    jobs = PLAN["stages"]
    assert len({j["id"] for j in jobs.values()}) == len(jobs) == 5
    assert sum(j["minutes"] * j["gpus"] for j in jobs.values()) == 150
    assert sum(j["minutes"] * j["cpus"] for j in jobs.values()) == 2180
    prev = None
    for name, job in jobs.items():
        args = launch.command(PLAN, name, "a" * 40)
        assert args[args.index("--id") + 1] == job["id"]
        assert "--no-requeue" in args
        assert ("--gres=gpu:1" in args) == bool(job["gpus"])
        assert ("--dopo" in args) == (prev is not None)
        if prev is not None:
            assert args[args.index("--dopo") + 1] == prev
        prev = job["id"]
    with pytest.raises(ValueError):
        launch.command(PLAN, "checkout", "a" * 8)


def test_authenticated_predecessor(tmp_path):
    sha, plan_sha = "b" * 40, "a" * 64
    output = tmp_path / "benchmark/benchmark.json"
    output.parent.mkdir()
    output.write_text('{"passed":true}')
    receipt = tmp_path / "receipts/benchmark.json"
    receipt.parent.mkdir()
    receipt.write_text(json.dumps(dict(stage="benchmark", logical_id=PLAN["stages"]["benchmark"]["id"],
                           code_sha=sha, plan_sha256=plan_sha, result_sha256=stage.digest(output), complete=True)))
    assert stage.verify_predecessor(tmp_path, "infer", PLAN, sha, plan_sha) == stage.digest(receipt)
    output.write_text('{"passed":false}')
    with pytest.raises(ValueError, match="result_sha256"):
        stage.verify_predecessor(tmp_path, "infer", PLAN, sha, plan_sha)
