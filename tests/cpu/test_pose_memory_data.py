import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.pose_memory import data as D


def _row(start=0, **extra):
    row = dict(user="u", side="left", session="s", stem="a", recording=0,
               start=start, fs=2000., n_patches=160, stage="move")
    return {**row, **extra}


def test_chain_uses_raw_window_edges_and_retains_every_index():
    rows = [_row(x) for x in (16000, 0, 8000, 24400, 32400, 42000)]
    assert D.chains(rows) == [[1, 2, 0], [3, 4], [5]]


@pytest.mark.parametrize("change", [dict(user="b"), dict(session="t"), dict(side="right"),
                                    dict(stem="other"), dict(recording=2)])
def test_chain_never_crosses_identity(change):
    assert sorted(D.chains([_row(), _row(8000, **change)])) == [[0], [1]]


@pytest.mark.parametrize("row", [_row(), _row(7600), _row(-1), _row(fs=1000.), _row(n_patches=159)])
def test_bad_chain(row):
    with pytest.raises(ValueError):
        D.chains([_row(), row])


def _cache():
    rows = [_row(), _row(8000)]
    lat = np.broadcast_to(np.arange(160, dtype=np.float16)[None, :, None], (2, 160, 384)).copy()
    mask = np.ones((2, 160, 20), dtype=bool)
    mask[0, 6, :] = False
    target = np.full(mask.shape, 3., dtype=np.float32)
    target[~mask] = np.nan
    return dict(meta_json=json.dumps(rows), config_json=json.dumps(dict(D.IDENTITY, split="train")),
                n_recordings=1, has_head=True, dim=384, lat=lat, pre=lat*2,
                key_time_valid=np.ones((2, 160), bool), mask=mask, target=target,
                pred=np.full_like(target, 1.), std=np.full((2, 20), 0.25, dtype=np.float32))


def _pin(tmp_path, monkeypatch, raw):
    path = tmp_path / "train.npz"
    np.savez_compressed(path, **raw)
    for d, v in ((D.PATHS, path), (D.SIZES, path.stat().st_size), (D.COUNTS, (2, 1, 1)),
                 (D.SHA256, hashlib.sha256(path.read_bytes()).hexdigest()),
                 (D.USERS_SHA, D._digest(["u"])), (D.META_SHA, D._digest([_row(), _row(8000)]))):
        monkeypatch.setitem(d, "train", v)


def test_load_post_not_pre_degrees_support_and_observation_independence(tmp_path, monkeypatch):
    raw = _cache()
    _pin(tmp_path, monkeypatch, raw)
    out = D.load("train")
    x, valid, err = (out[k] for k in ("features", "valid", "error"))
    assert x.dtype == np.float32 and x.shape == (2, 8, 384)
    np.testing.assert_array_equal(x[0, :, 7], np.arange(8)*20 + 9.5)
    assert valid.shape == (2, 148) and valid.sum() == 295 and not valid[0, 0]
    np.testing.assert_allclose(err[valid], 90/np.pi)
    assert err.shape == (2, 148, 20) and not err[~valid].any()
    assert out["audit"]["adjacent_pairs"] == 1
    json.dumps(out["audit"], allow_nan=False)
    raw["mask"][0] = False
    raw["target"][1] = -8
    raw["pred"][1] = 4
    _pin(tmp_path, monkeypatch, raw)
    changed = D.load("train")
    np.testing.assert_array_equal(changed["features"], x)
    assert changed["audit"]["adjacent_pairs"] == 1 and changed["audit"]["supported_windows"] == 1
    monkeypatch.setitem(D.SHA256, "train", "0"*64)
    with pytest.raises(ValueError, match="SHA256"):
        D.load("train")


@pytest.mark.parametrize("failure", ["split", "checkpoint", "ordering", "nonfinite", "support", "valid_time"])
def test_reject_inconsistent_payload(tmp_path, monkeypatch, failure):
    raw = _cache()
    if failure == "split":
        raw["config_json"] = json.dumps(dict(D.IDENTITY, split="val"))
    elif failure == "checkpoint":
        raw["config_json"] = json.dumps(dict(D.IDENTITY, split="train", checkpoint_step=19618))
    elif failure == "ordering":
        raw["meta_json"] = json.dumps([_row(8000), _row()])
    elif failure == "nonfinite":
        raw["lat"][0, 0, 0] = np.nan
    elif failure == "support":
        raw["mask"][0, 8, 2] = False
    else:
        raw["key_time_valid"][1, 27] = False
    _pin(tmp_path, monkeypatch, raw)
    with pytest.raises(ValueError):
        D.load("train")


def test_historical_user_and_cache_pins_are_disjoint():
    pins = json.loads((Path(__file__).parent / "data/pose_temponet_cache_users_20261120.json").read_text())
    assert set(pins["train"]["users"]).isdisjoint(pins["val"]["users"])
    for split in ("train", "val"):
        assert D._digest(sorted(pins[split]["users"])) == D.USERS_SHA[split]
        assert D.SHA256[split] == pins[split]["cache_pin_sha256"]
        assert D.PATHS[split] == Path(pins[split]["cache_path"])
    with pytest.raises(ValueError):
        D.load("test")
