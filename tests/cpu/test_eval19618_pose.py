"""Operational gates, paired statistics and end-to-end 40/15 user ridge oracle."""
from copy import deepcopy
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import eval19618_pose as P
import contrastive_compare as C
from test_contrastive_compare import inputs, audits
from test_tokenizer_pose_readout import data

Q = P.Q
PINS = {arm: str(i + 1) * 64 for i, arm in enumerate(C.ARMS)}


def replicas(old):
    cells = {}
    for arm in C.ARMS:
        cell = deepcopy(old["cells"]["T100-G"])
        cell.update(arm=arm, checkpoint_sha256=PINS[arm], pre_projection=True)
        cells[arm] = cell
    return cells


def test_import_pinned_reference_and_numeric_context(tmp_path, monkeypatch):
    old, refs = P.history()
    P._numeric(old["runtime"], old)
    g = P._metrics(old["cells"]["T100-G"])
    assert g["E_dyn"] == pytest.approx(.8389325042798939)
    assert g["users"] == 15 and g["windows"] == 8327 and g["alpha"] == 1.e5
    assert g["correlation"] == pytest.approx(.4014428863)
    assert g["variance_ratio"] == pytest.approx(.1688152354)
    assert g["mae_rad"] == pytest.approx(.3000681895)
    assert set(refs["train"]["users"]).isdisjoint(refs["val"]["users"])
    with pytest.raises(ValueError, match="numerical runtime"):
        P._numeric({**old["runtime"], "torch_threads": 1}, old)
    tampered = tmp_path / "report.json"
    tampered.write_bytes(P.REFERENCE.read_bytes() + b"\n")
    monkeypatch.setattr(P, "REFERENCE", tampered)
    with pytest.raises(ValueError, match="changed pose reference"):
        P.history()


def test_training_only_fit_and_identical_predictions_to_frozen_reader():
    d = data()
    folds = [["a", "c"], ["b", "d"]]
    w, b, fit = P._ridge(d, folds)
    rw, rb, expected = Q.fit_reader(d, folds)
    for key in ("selection", "coefficients_sha256", "fit_support_sha256"):
        assert expected[key] == fit[key]
    np.testing.assert_array_equal(w, rw)
    np.testing.assert_array_equal(b, rb)
    changed = deepcopy(d)
    changed["target"][~changed["mask"]] = 1e9
    changed["target"][:, :6] = 1e13
    changed["target"][:, -6:] = 1e13
    assert P._ridge(changed, folds)[2]["coefficients_sha256"] == fit["coefficients_sha256"]
    with pytest.raises(ValueError, match="folds changed"):
        P._ridge(d, folds[::-1])


@pytest.mark.parametrize("wall,expect", [(150, False), (200, True), (2700, True)])
def test_fit_gate_counts_elapsed_and_reserve(wall, expect):
    timing = {"statistics_seconds": 1., "three_eigensystems_seconds": .1}
    gate = P._gate(4., timing, 20., wall)
    assert gate["required_remaining_s"] == 180
    assert gate["passed"] is expect
    with pytest.raises(ValueError, match="budget"):
        P._gate(4., timing, 20., 2701)
    with pytest.raises(ValueError, match="timing"):
        P._gate(4., {**timing, "statistics_seconds": float("nan")}, 20., wall)


@pytest.mark.parametrize("change", ["teacher", "step", "arm", "pre_projection", "checkpoint", "train", "val", "threshold",
                                    "folds", "alpha", "extension", "flag", "grid", "sse", "targets", "denominator",
                                    "user", "counts", "mae"])
def test_admission_checks_every_cell_against_historical_support(change):
    old, refs = P.history()
    cell = replicas(old)["CN"]
    P._verify_cell(cell, "CN", PINS["CN"], old, refs)
    analysis = cell["analysis"]
    g = analysis["groups"]["dynamic"]
    users = g["centered"]["per_user"]
    user = sorted(users)[0]
    selection = cell["fit"]["selection"]
    if change == "teacher":
        cell["which"] = "student"
    elif change == "step":
        cell["checkpoint_step"] = 5000
    elif change == "arm":
        cell["arm"] = "CR"
    elif change == "pre_projection":
        cell["pre_projection"] = False
    elif change == "checkpoint":
        cell["checkpoint_sha256"] = PINS["CR"]
    elif change == "train":
        cell["fit"]["fit_support_sha256"] = "a" * 64
    elif change == "val":
        analysis["support_sha256"] = "a" * 64
    elif change == "threshold":
        analysis["dynamic_threshold"] += 1e-6
    elif change == "folds":
        selection["fold_users"].reverse()
    elif change == "alpha":
        selection["alpha"] *= 10
    elif change == "extension":
        selection["extensions"]["upper"] += 1
    elif change == "flag":
        selection["boundary_unresolved"] = True
    elif change == "grid":
        selection["grid"].pop()
    elif change == "sse":
        selection["grid"][1]["mse"] = -1
    elif change == "targets":
        analysis["targets_sha256"]["metadata"] = "c" * 64
    elif change == "denominator":
        users[user]["sums"]["vary"] += .01
    elif change == "user":
        del users[user]
    elif change == "counts":
        users[user]["n_valid_elements"] += 1
    elif change == "mae":
        g["mae_per_user"][user]["n_valid_elements"] += 1
    with pytest.raises(ValueError):
        P._verify_cell(cell, "CN", PINS["CN"], old, refs)


@pytest.mark.parametrize("bad", [{"C0": "a" * 64}, dict.fromkeys(C.ARMS, "f" * 64),
                                 {**PINS, "CN": P.PINS["checkpoint"]}, {**PINS, "C0": "short"}])
def test_three_distinct_endpoints_required(bad):
    with pytest.raises(ValueError, match="three distinct"):
        P._grid(bad)


def test_paired_contrasts_and_joint_are_identical_even_with_weighted_errors():
    old, _ = P.history()
    cells = replicas(old)
    for arm, scale in (("C0", .99), ("CN", 1.03), ("CR", .9)):
        rows = cells[arm]["analysis"]["groups"]["dynamic"]["centered"]["per_user"]
        for i, row in enumerate(rows.values()):
            row["sums"]["centered"] *= scale * (1 + i * (.03 if arm == "CN" else .01))
    result = P._summary(cells, old)
    assert result["descriptive_only"] and not result["decision_valid"]
    assert "useful_superiority" not in result["contrasts"]["CN_minus_C0"]["E_dyn"]
    assert "ci_simultaneous" not in result["C0_minus_T100-G"]
    # Independent bootstrap with user weights. A mean of per-user ratios or
    # a shared point estimate as denominator for every draw must fail here.
    users = result["pose"]["users"]
    draw = np.random.default_rng(20261116).integers(0, len(users), (100000, len(users)))
    allcells = {**cells, "T100-G": old["cells"]["T100-G"]}
    def errors(arm):
        rows = allcells[arm]["analysis"]["groups"]["dynamic"]["centered"]["per_user"]
        return np.array([rows[u]["sums"]["centered"] for u in users])
    for first, second in (*C.PAIRS, ("C0", "T100-G")):
        x, y = errors(first), errors(second)
        expected = 100 * (1 - x[draw].sum(1) / y[draw].sum(1))
        got = (result["C0_minus_T100-G"] if second == "T100-G"
               else result["contrasts"][first + "_minus_" + second]["E_dyn"])
        assert got["benefit"] == pytest.approx(100 * (1 - x.sum() / y.sum()))
        np.testing.assert_allclose(got["ci95"], np.quantile(expected, [.025, .975]), atol=1e-12)
    records = audits()
    for r in records:
        r["checkpoint_sha256"] = PINS[r["arm"]]
    joint = C.compare(inputs()[0], cells, audit_records=records)
    P.check_joint(result, joint)
    joint["bootstrap"]["seed"] += 1
    with pytest.raises(ValueError, match="bootstrap"):
        P.check_joint(result, joint)
    joint["bootstrap"]["seed"] -= 1
    joint["contrasts"]["CN_minus_CR"]["E_dyn"]["ci95"][0] += .01
    with pytest.raises(ValueError, match="E_dyn differ"):
        P.check_joint(result, joint)


def test_ridge_at_boundary_estimates_survive_but_interpretation_withheld():
    d = data()
    d["target"][:] = 0  # equal scores, always select the smallest alpha
    _, _, fit = P._ridge(d, [["a", "c"], ["b", "d"]])
    assert fit["selection"]["boundary_unresolved"]
    assert fit["selection"]["extensions"] == {"lower": 3, "upper": 0}
    old, _ = P.history()
    cells = replicas(old)
    cells["CR"]["fit"] = fit
    result = P._summary(cells, old)
    assert result["reading"] == "interpretation_withheld"
    assert result["contrasts"]["CR_minus_C0"]["E_dyn"]["benefit"] == pytest.approx(0)


def test_pose_pipeline_synthetic_40_15_users_real_ridge_report_and_tampering(tmp_path, monkeypatch):
    # Synthetic caches use production geometry with fewer windows per user.
    # Only the upstream extractor, known support and hardware are simulated.
    old, refs = P.history()
    code = P._head()
    runtime = {**old["runtime"], "code_sha": code}
    monkeypatch.setattr(Q, "runtime_identity", lambda expected: runtime)
    src = tmp_path / "extraction"
    src.mkdir()
    P._write(src / "receipt.json", {"stub": True})
    pins, sizes = {}, {}
    for split in ("train", "val"):
        users = refs[split]["users"]
        n = len(users) * 2
        path = src / (split + ".npz")
        rng = np.random.default_rng(123 if split == "train" else 321)
        lat = rng.standard_normal((n, 160, 384)).astype(np.float16)
        target = (lat[:, :, :20].astype(np.float64) + rng.standard_normal((n, 160, 20)) * .2).astype(np.float32)
        meta = [{"user": uid, "n_patches": 160} for uid in users for _ in range(2)]
        cfg = {"which": "teacher", "split": split, "code_sha": code, "pose_stats_sha256": Q.E.STATS_SHA,
               "checkpoint_pose_stats_sha256": Q.E.STATS_SHA, "n_windows": 10, "window_s": 4.,
               "seed": 20261026, "per_side": False}
        np.savez(path, lat=lat, target=target, mask=np.ones_like(target, dtype=bool),
                 pose_var=np.resize(np.array([.1, .6], np.float32), n), std=np.ones((n, 20), np.float32),
                 n_recordings=n, config_json=json.dumps(cfg), meta_json=json.dumps(meta), dim=384, has_head=True)
        pins[split] = {**P._pin(path), "bytes": path.stat().st_size}
        sizes[split] = {"n_windows": n, "n_users": len(users), "n_recordings": n}
        support = Q.read_targets(path)
        refs[split]["targets"] = Q.target_signature(support)
    old["cells"]["T100-G"]["analysis"] = Q.summarize(support, target[:, 6:-6].astype(np.float64) * .8)
    monkeypatch.setattr(Q, "SELECTION", sizes)
    monkeypatch.setattr(P, "history", lambda: (old, refs))
    def validate(folder, arm, task, checkpoint, current):
        assert task == "pose" and checkpoint == PINS[arm] and folder == src and current == code
        return pins
    monkeypatch.setitem(sys.modules, "release.eval19618_extract", SimpleNamespace(validate_receipt=validate))
    with pytest.raises(ValueError, match="timing exceeds"):
        P.fit("C0", src, PINS["C0"], tmp_path / "short", wall_s=60)
    assert not (tmp_path / "short" / "report.json").exists()
    folders = {a: tmp_path / a for a in C.ARMS}
    for arm in C.ARMS:
        P.fit(arm, src, PINS[arm], folders[arm], wall_s=2700)
    out = tmp_path / "result"
    P.report(folders, PINS, out)
    result = P.verify_report(out, PINS)
    assert "T100-G" in (out / "report.md").read_text()
    assert result["pose"]["users"] == refs["val"]["users"]
    for row in result["contrasts"].values():
        assert row["E_dyn"]["ci95"] == [0., 0.]
    result["contrasts"]["CN_minus_C0"]["E_dyn"]["benefit"] = 4
    (out / "report.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="pose statistics"):
        P.verify_report(out, PINS)
    path = folders["C0"] / "predictions.npy"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="ridge files changed"):
        P.report(folders, PINS, tmp_path / "other")
