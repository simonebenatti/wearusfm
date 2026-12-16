"""Regression cases for common-support aggregation and the frozen report."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from real_pose_paired import analysis as A


def fixture():
    # A has three valid times and one valid time; B has two valid times.
    rows = [dict(user=u, stem="stem" + str(i), start=400 * i) for i, u in enumerate("aab")]
    flags = np.array([A.THRESHOLD, np.nan, 0.3])
    support = np.array([[1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=bool)
    y = np.array([[-1, 0, 1], [10, 0, 0], [-4, 4, 0]], dtype=np.float32)[:, :, None]
    mu, sd = np.array([1.5], dtype=np.float32), np.array([2.0], dtype=np.float32)
    fm = (0.5 * y).astype(np.float64)
    raw = mu + sd * (0.75 * y + 1).astype(np.float64)
    ema = mu + sd * y.astype(np.float64)
    for arr in (y, fm, raw, ema):
        arr[~support] = np.nan
    return rows, flags, support, y, fm, raw, ema, mu, sd


def run_fixture(batch=2, params=None):
    rows, flags, support, y, fm, raw, ema, mu, sd = fixture() if params is None else params
    counts = A.group_counts(sorted({r["user"] for r in rows}), rows, flags, support, 1)
    acc, mae = A.accumulate_panel(rows, flags, support, y, fm, raw, ema, mu, sd, batch=batch)
    return A.estimates(acc, mae, counts, n_boot=256), counts


def test_dynamic_weighting_physical_mae_and_singleton():
    result, counts = run_fixture()
    assert counts[0] == dict(user="a", group="all", selected_windows=2, undefined_pose_var=1, possible_elements=6,
                             supported_windows=2, mae_cells=2, valid_elements=4, centered_windows=1, centered_cells=1,
                             centered_elements=3)
    lev = result["levels"]
    assert lev["fm"]["E_dyn"]["point"] == pytest.approx(.25)
    assert lev["raw"]["E_dyn"]["point"] == pytest.approx(.0625)
    assert lev["fm"]["rho"]["point"] == pytest.approx(1)
    assert lev["raw"]["r"]["point"] == pytest.approx(.75**2)
    # A abs errors 1,0,1,10. B abs errors 4,4.
    assert lev["fm"]["pooled_mae_all_rad"]["point"] == pytest.approx(20 / 6)
    assert lev["fm"]["mae_all_deg"]["point"] == pytest.approx(np.rad2deg((3 + 4) / 2))
    assert lev["fm"]["mae_dynamic_deg"]["point"] == pytest.approx(np.rad2deg((2 / 3 + 4) / 2))
    raw = result["comparisons"]["raw"]
    assert raw["G_percent"]["point"] == pytest.approx(-300)
    assert raw["reading"] == "vantaggio_pratico_TEMPONet"
    assert result["per_user"][0]["delta_raw_minus_fm_all_deg"] == pytest.approx(np.rad2deg((2.5+2+1.5+3)/4 - 3))
    assert run_fixture(batch=1) == (result, counts)


def test_centred_ratio_recomputed_from_sums_on_each_draw():
    params = fixture()
    raw = params[5]
    y = params[3]
    raw[2] = 1.5 + 2 * (-.5 * y[2] + .2)
    result, _ = run_fixture(params=params)
    index = np.random.default_rng(A.SEED).integers(0, 2, (256, 2), dtype=np.int64)
    xs = np.asarray([.25**2 * 2, 1.5**2 * 32])
    ys = np.asarray([2, 32])
    e_draws = xs[index].sum(axis=1) / ys[index].sum(axis=1)
    assert result["levels"]["raw"]["E_dyn"]["ci95"] == pytest.approx(np.percentile(e_draws, [2.5, 97.5]))
    expected_gain = 100 * (1 - .25 / (xs.sum() / ys.sum()))
    assert result["comparisons"]["raw"]["G_percent"]["point"] == pytest.approx(expected_gain)
    digest = hashlib.sha256(json.dumps([index.dtype.str, index.shape]).encode() + index.tobytes()).hexdigest()
    assert result["bootstrap"]["indices_sha256"] == digest
    assert result["comparisons"]["ema"]["G_percent"]["point"] is None
    assert result["comparisons"]["ema"]["reading"] == "non_valutabile"


def test_invalid_bootstrap_draws_disable_only_affected_metrics():
    params = fixture()
    # User A is constant in time; draws containing only A must be counted.
    params[3][0] = 0
    result, _ = run_fixture(params=params)
    indices = np.random.default_rng(A.SEED).integers(0, 2, (256, 2))
    n = int(np.sum(np.all(indices == 0, axis=1)))
    e = result["levels"]["fm"]["E_dyn"]
    assert e["invalid_replicates"] == n > 0 and not e["evaluable"]
    assert e["point"] is not None and e["ci95"] is None
    assert result["comparisons"]["raw"]["reading"] == "non_valutabile"
    assert result["comparisons"]["raw"]["mae_all_deg_TEMP_minus_FM"]["evaluable"]


def test_missing_prediction_fails_with_window_joint_patch():
    params = fixture()
    params[5][2, 1, 0] = np.nan
    with pytest.raises(ValueError, match=r"raw: nonfinite on support user=b stem=stem2 start=800 p=7 joint=0"):
        run_fixture(params=params)


@pytest.mark.parametrize("point,ci,category", [
    (2, [.000001, 3], "vantaggio_pratico_FM"), (-2, [-3, -.000001], "vantaggio_pratico_TEMPONet"),
    (2, [0, 4], "inconclusivo"), (-2, [-4, 0], "inconclusivo"), (1.999999, [.1, 3], "differenza_piccola_direzione_risolta"),
    (-1.9, [-4, -.1], "differenza_piccola_direzione_risolta"), (0, [-2, 2], "inconclusivo")])
def test_reading_boundaries(point, ci, category):
    assert A.verdict(dict(point=point, ci95=ci)) == category


def test_c1_discordance_dynamic_mae_and_ema_notes():
    result, _ = run_fixture()
    c = result["comparisons"]["raw"]
    c["rho_TEMP_minus_FM"]["ci95"] = [-.1, -.02]
    c["mae_all_deg_TEMP_minus_FM"] = dict(point=.5, ci95=[.1, .9])
    c["reading"] = "inconclusivo"
    result["levels"]["fm"]["E_dyn"]["point"] = 1.
    notes = "\n".join(A.diagnoses(result))
    for phrase in ("errore centrato minore, correlazione con il movimento minore",
                   "E_dyn minore e maggiore errore di postura", "G è inconclusivo",
                   "categoria di G cambia", "WearUsFM 30M ha E_dyn ≥ 1"):
        assert phrase in notes
    c["rho_TEMP_minus_FM"]["ci95"] = [-.2, 0]
    assert "correlazione con il movimento minore" not in "\n".join(A.diagnoses(result))


def test_traces_from_crop_hash_ties_and_fewer_than_three():
    rows = [dict(user=u, stem=f"r{i}", start=400 * i) for i, u in enumerate("aabbcd")]
    mask = np.zeros((len(rows), 148, 20), bool)
    mask[:, :100, 6] = True
    mask[4, 99, 6] = False  # 99 eligible crop times
    dyn = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    picks = A.select_traces(rows, dyn, mask)
    assert len(picks) == 2 and {p["user"] for p in picks} == {"a", "b"}
    assert picks == sorted(picks, key=lambda p: p["user_sha256"])
    expected = min(range(2), key=lambda i: hashlib.sha256(
        f"realpose-v1|window|a|r{i}|{400*i}".encode()).hexdigest())
    assert next(p["row"] for p in picks if p["user"] == "a") == expected
    assert all(p["valid_patches"] == 100 for p in picks)
    assert A.select_traces(rows, dyn, np.zeros_like(mask[:, :, 6])) == []
    mask[:] = True
    assert len(A.select_traces(rows, np.ones_like(dyn), mask)) == 3


def test_charts_use_available_traces_and_empty_selection(tmp_path):
    pytest.importorskip("matplotlib")
    rows = [dict(user="a", stem="record", start=0)]
    mask = np.ones((1, 148), bool)
    mask[:, 20:30] = False
    values = np.ones((1, 148, 20))
    args = (values, values, values, mask, np.zeros(20), np.ones(20))
    people = {"per_user": [dict(user="a", fm_all_deg=11., raw_all_deg=10.)]}
    A.write_figures(tmp_path, people, [], *args)
    assert (tmp_path / "mae_by_user.png").is_file() and not (tmp_path / "trace.png").exists()
    A.write_figures(tmp_path, people, A.select_traces(rows, np.array([True]), mask), *args)
    assert (tmp_path / "trace.png").read_bytes().startswith(b"\x89PNG")
