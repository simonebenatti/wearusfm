"""Recovery regressions on small receipts, no cluster, model weights or raw data required."""
from pathlib import Path
import json
import runpy
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import ce19_cpu_recovery as R


HERE = R.SRC.parent / "cn_cpu_recovery_20261217"
CHECK = runpy.run_path(str(HERE / "recheck.py"))["validate"]


def test_recomputed_statistics_match():
    result = CHECK(R.read(HERE / "report.json"))
    saved = R.read(HERE / "recheck.json")
    assert result["verified"] and saved["source_report_sha256"] == R.P.sha(HERE / "report.json")
    assert result["bootstrap_draws_sha256"] == saved["bootstrap_draws_sha256"]


@pytest.mark.parametrize("arm", ["C0", "CR"])
def test_linux_controls_reject_drift(arm):
    row = R.read(HERE / (arm + ".json"))
    old, refs = R.P.history()
    assert R.reference_check(arm, row["cell"], old, refs) == row["reproduction"]
    row["cell"]["analysis"]["groups"]["dynamic"]["mae_rad"] += 1.01e-6
    with pytest.raises(ValueError, match="cross-platform tolerance"):
        R.reference_check(arm, row["cell"], old, refs)


@pytest.mark.parametrize("field, message", [
    ("checkpoint", "CN"), ("support", "CN support"), ("verdict", "scope"),
    ("interval", "intervals"), ("error", "E_dyn"), ("draws", "resampled users")])
def test_statistical_replay_fails_closed(field, message):
    r = R.read(HERE / "report.json")
    if field == "checkpoint":
        r["cells"]["CN"]["checkpoint_sha256"] = r["cells"]["CR"]["checkpoint_sha256"]
    elif field == "support":
        r["cells"]["CN"]["analysis"]["support_sha256"] = "0" * 64
    elif field == "verdict":
        r["decision_valid"] = True
    elif field == "interval":
        r["contrasts"]["CR_minus_C0"]["E_dyn"]["ci_simultaneous"][0] += .2
    elif field == "error":
        r["metrics"]["CN"]["E_dyn"] += 1e-5
    else:
        r["pose"]["draws_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=message):
        CHECK(r)


def test_missing_gpu_receipt_cannot_be_promoted(tmp_path):
    parents = R.read(R.SRC / "analysis/g1/g1.json")["parents"]
    for arm in R.P.ARMS:
        row = R.read(HERE / (arm + ".json"))
        if arm == "CN":
            row["inputs"]["gpu_receipt"] = True
        (tmp_path / (arm + ".json")).write_text(json.dumps(row))
    with pytest.raises(ValueError, match="invalid CPU receipt"):
        R.combine(tmp_path, {"parents": parents})
    assert not (tmp_path / "report.json").exists()
