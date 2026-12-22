"""Receipt, release and cross-check tests using fake files only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.pose_mae import collect, verify


def test_cli_rejects_unreleased_before_touching_outputs(monkeypatch, tmp_path):
    plan = tmp_path / "fake_plan.json"
    plan.write_text('{"status": "blocked"}')
    out = tmp_path / "out"
    monkeypatch.setattr(collect, "PLAN", plan)
    monkeypatch.setattr(sys, "argv", ["collect", "--frozen", "--out", str(out)])
    with pytest.raises(ValueError, match="blocked"):
        collect.main()
    assert not out.exists()


def fake_outputs():
    models = {k: {"macro_deg": 12} for k in ("fm", "raw", "ema")}
    per_user = {str(i): {"mae_deg": {"fm": 12}, "elements": 2746340} for i in range(15)}
    desc = dict(all=dict(users=15, windows=18548, supported_windows=16647, elements=41195100,
                         per_user=per_user, models=models),
                by_condition={"User": {"elements": 41195100}, "User-Stage": {"elements": 0}})
    counterpart = {k: {"mae": v["mae_deg"].copy(), "elements": v["elements"]} for k, v in per_user.items()}
    oracle = dict(users=15, ci95_deg={"corrected": [5, 6]}, decision="investigate_level_from_emg",
                  per_user=counterpart)
    missing = dict(users=0, ci95_deg={}, decision="descriptive_only")
    diag = dict(window_oracle=oracle, B={"other_session": {"4": missing}}, C={"one": missing})
    audit = dict(status="passed", metadata={"status": "passed"},
                 crop_parity={k: {"mae_all_deg": 12} for k in models})
    return desc, diag, audit


def test_parity_checks_each_user_and_condition():
    desc, diag, audit = fake_outputs()
    collect._check_parity(desc, diag, audit)
    diag["window_oracle"]["per_user"]["0"]["mae"]["fm"] += 1
    with pytest.raises(ValueError, match="baselines"):
        collect._check_parity(desc, diag, audit)
    desc["by_condition"]["User"]["elements"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        collect._check_parity(desc, diag, audit)


def test_fake_collection_and_verification(monkeypatch, tmp_path):
    desc, diag, audit = fake_outputs()
    out, stats, plan = (tmp_path / k for k in ("out", "pose_stats.json", "plan.json"))
    stats.write_text('{"all": {"mean": [0]}}')
    plan.write_text('{"status": "released"}')
    content = stats.read_bytes()
    audit.update(inputs={"pose_stats.json": dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())})
    monkeypatch.setattr(collect, "PLAN", plan)
    monkeypatch.setattr(collect, "_paths", lambda: ({"val.npz": stats}, stats, tmp_path / "csv"))
    monkeypatch.setattr(collect.panel, "load", lambda folder, st: ({"rows": []}, deepcopy(audit)))
    monkeypatch.setattr(collect.metadata, "conditions", lambda *args: (np.array([]), {"status": "passed"}))
    monkeypatch.setattr(collect.p1, "analyze", lambda *args: desc)
    monkeypatch.setattr(collect.p2, "analyze", lambda *args: diag)
    monkeypatch.setattr(verify.subprocess, "check_output", lambda *a, **k: plan.read_bytes())
    sha = "1" * 40
    collect._collect(out, sha, "123")
    assert set(f.name for f in out.iterdir()) == {"receipt.json", "p1.json", "p2.json", "audit.json"}
    digest = hashlib.sha256((out / "receipt.json").read_bytes()).hexdigest()
    assert verify.verify(out, sha, "123", digest)["window"] == "investigate_level_from_emg"
    with pytest.raises(FileExistsError):
        collect._collect(out, sha, "123")
    with pytest.raises(ValueError, match="job"):
        verify.verify(out, sha, "124", digest)
    (out / "p1.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="artifact digest"):
        verify.verify(out, sha, "123", digest)
    with pytest.raises(ValueError, match="receipt digest"):
        verify.verify(out, sha, "123", "0" * 64)
