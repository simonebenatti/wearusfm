"""CPU checks for the secondary reader. No live jobs or real checkpoint needed."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from delta19 import ridge as R

P, Q = R.P, R.Q


@pytest.fixture
def pair():
    c0, reference = R._control(*P.history())
    assert reference["sha256"] == "83c77ddbf5bcaa3158898bf354c4b0cd52343bb40763d734add4e40e11a46c63"
    assert P._metrics(c0)["E_dyn"] == pytest.approx(.842550462648354)
    delta = deepcopy(c0)
    delta.update(arm="DELTA", checkpoint_sha256=R.DELTA_SHA)
    return c0, delta


def test_pooled_bootstrap_including_nonuniform_errors(pair):
    c0, delta = pair
    ref = c0["analysis"]["groups"]["dynamic"]["centered"]
    new = delta["analysis"]["groups"]["dynamic"]["centered"]
    errors = np.array([ref["per_user"][u]["sums"]["centered"] for u in sorted(ref["per_user"])])
    multiplier = np.linspace(.90, 1.15, 15)
    for u, scale in zip(sorted(new["per_user"]), multiplier):
        new["per_user"][u]["sums"]["centered"] *= scale
    new["centered_mse_ratio"] = float(errors @ multiplier / ref["sums"]["vary"])
    result = R._paired(c0, delta)
    assert result["descriptive_only"] and not result["decision_valid"]
    assert result["bootstrap"]["invalid"] == 0
    assert result["benefit_pct"] == pytest.approx(100 * (1 - errors @ multiplier / errors.sum()))
    draw = np.random.default_rng(20261102).integers(0, 15, (2000, 15))
    counts = np.asarray([np.bincount(u, minlength=15) for u in draw])
    expected = 100 * (1 - (counts @ (errors * multiplier)) / (counts @ errors))
    np.testing.assert_allclose(result["ci95_pct"], np.quantile(expected, [.025, .975]), atol=1e-12)


@pytest.mark.parametrize("change", ["step", "identity", "arm", "fold", "threshold", "support", "denominator", "score"])
def test_mixed_reference_is_rejected(pair, change):
    c0, delta = pair
    g = delta["analysis"]["groups"]["dynamic"]["centered"]
    if change == "step":
        delta["checkpoint_step"] = 49046
    elif change == "identity":
        delta["checkpoint_sha256"] = c0["checkpoint_sha256"]
    elif change == "arm":
        delta["arm"] = "CN"
    elif change == "fold":
        delta["fit"]["selection"]["fold_users"].reverse()
    elif change == "threshold":
        delta["analysis"]["dynamic_threshold"] += 1e-6
    elif change == "support":
        del g["per_user"][next(iter(g["per_user"]))]
    elif change == "denominator":
        next(iter(g["per_user"].values()))["sums"]["vary"] += .001
    elif change == "score":
        g["centered_mse_ratio"] += .01
    with pytest.raises(ValueError):
        R._paired(c0, delta)


def test_unresolved_selection_withholds_contrast(pair):
    pair[1]["fit"]["selection"]["boundary_unresolved"] = True
    result = R._paired(*pair)
    assert not result["ridge_selection_resolved"]
    assert result["ci95_pct"] is result["benefit_pct"] is None


def test_missing_bootstrap_denominator_withholds_entire_interval(pair):
    c0, delta = pair
    ref = c0["analysis"]["groups"]["dynamic"]["centered"]
    for row in ref["per_user"].values():
        row["sums"]["centered"] = 0.
    ref["centered_mse_ratio"] = 0.
    result = R._paired(c0, delta)
    assert result["bootstrap"]["invalid"] == 2000
    assert result["ci95_pct"] is result["benefit_pct"] is None


def test_rejects_tampered_c0_report(tmp_path, monkeypatch):
    for name in ("control/C0-ridge/passed.json", "analysis/C0-ridge/report.json"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_bytes((R.BASE / name).read_bytes())
    (tmp_path / name).write_text("{}")
    monkeypatch.setattr(R, "BASE", tmp_path)
    with pytest.raises(ValueError, match="artifact size"):
        R._control(*P.history())


@pytest.mark.parametrize("key, value", [
    ("checkpoint", "c0/checkpoint.pt"), ("checkpoint_step", 5000), ("checkpoint_sha256", "0" * 64),
])
def test_wrong_optional_checkpoint_fields_rejected(tmp_path, key, value):
    path = tmp_path / "fake.npz"
    np.savez(path, config_json=json.dumps({"checkpoint": R.DELTA_PATH, key: value}))
    with pytest.raises(ValueError, match="wrong DELTA checkpoint"):
        R._candidate(path, "train", P._head(), {})


def test_full_reader_and_saved_cpu_outputs(tmp_path, monkeypatch):
    """Run the actual folds, benchmark, selection, solver and predictor on tiny caches."""
    rng = np.random.default_rng(731)
    old, _ = P.history()
    refs, data, paths = {}, {}, {}
    for split, n in (("train", 40), ("val", 15)):
        cfg = {"checkpoint": R.DELTA_PATH, "which": "teacher", "split": split, "code_sha": P._head(),
               "n_windows": 10, "window_s": 4., "seed": 20261026, "per_side": False,
               "pose_stats_sha256": Q.E.STATS_SHA, "checkpoint_pose_stats_sha256": Q.E.STATS_SHA}
        path = paths[split] = tmp_path / (split + ".npz")
        lat = rng.normal(size=(n, 160, 384)).astype(np.float16)
        target = (lat[:, :, :20] + rng.normal(size=(n, 160, 20))).astype(np.float32)
        users = [f"{split}-{i:02}" for i in range(n)]
        np.savez(path, lat=lat, target=target, mask=np.ones_like(target, dtype=bool),
                 std=np.ones((n, 20), np.float32), pose_var=np.full(n, .5, np.float32),
                 n_recordings=n, meta_json=json.dumps([{"user": u, "n_patches": 160} for u in users]),
                 dim=384, has_head=True, config_json=json.dumps(cfg))
        monkeypatch.setitem(Q.SELECTION, split, dict(n_recordings=n, n_windows=n, n_users=n))
        data[split] = Q.read_targets(path)
        refs[split] = {"targets": Q.target_signature(data[split]), "users": users}
    users = refs["train"]["users"]
    val = data["val"]
    c0 = {"arm": "C0", "analysis": Q.summarize(val, np.zeros_like(val["central_mask"], dtype=float)),
          "fit": {"n_features": 384, "n_users": 40, "fit_support_sha256": refs["train"]["targets"]["central_mask"],
                  "selection": {"alpha": 1.e5, "fold_users": [users[::2], users[1::2]]}}}
    # The tiny oracle replaces only the historical cohort and platform.
    monkeypatch.setattr(P, "history", lambda: (old, refs))
    monkeypatch.setattr(R, "_control", lambda *_: (c0, {}))
    monkeypatch.setattr(P, "_numeric", lambda *_: None)
    out = tmp_path / "fit"
    out.mkdir()
    report = R.run(paths["train"], paths["val"], out)
    json.dumps(report, allow_nan=False)
    assert report["gate"]["passed"] and report["comparison"]["benefit_pct"] > 0
    assert set(report["outputs"]) == {"timing.json", "predictions.npy", "coefficients.npz"}
    for f, pin in report["outputs"].items():
        Q.verify_file(out / f, pin["sha256"], pin["bytes"])
    with np.load(out / "coefficients.npz", allow_pickle=False) as fit:
        x = Q.read_data({"path": paths["val"]})
        pred = Q.predict(x["lat"], x["lengths"], fit["weights"], fit["bias"])
    np.testing.assert_array_equal(pred, np.load(out / "predictions.npy", allow_pickle=False))
    with pytest.raises(ValueError, match="empty directory"):
        R.run(paths["train"], paths["val"], out)
