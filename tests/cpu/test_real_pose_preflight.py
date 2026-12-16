"""Contract tests for the real-pose preflight, shared reducer and source ledger."""
import csv
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from real_pose_paired import geometry as G, preflight as P
from test_ingest_emg2pose_pose import _hdf5_bytes
from wearusfm.ingest import emg2pose, emg2pose_pose


def test_native_geometry_partial_noncentral_and_empty():
    ends, patch = G.window_geometry(7, 8007)
    assert ends[0] - 255 >= 7 and ends[0] - 10 - 255 < 7
    np.testing.assert_array_equal(ends[patch == 0], [319, 329, 339, 349, 359])
    valid = np.ones(800, bool)
    valid[31] = False
    valid[36:41] = False
    packed = G.pack_blocks(ends, patch, valid)
    selected = G.endpoint_valid(ends, patch, packed)
    assert packed[:2].tolist() == [30, 0]
    assert ends[selected & (patch == 0)].tolist() == [329, 339, 349, 359]
    out = G.reduce_patches(np.broadcast_to(ends[:, None], (len(ends), 20)), patch, selected)
    np.testing.assert_array_equal(out[0], np.full(20, 344.))
    assert np.isnan(out[1]).all()
    with pytest.raises(ValueError, match="outside recording"):
        G.window_geometry(8, 8007)


@pytest.fixture
def recording(tmp_path):
    """Emit real ingest sidecars, blocks and int16 signals through the two historical ingest functions."""
    row = dict(user="29ddab35d7", session="2022-04-07-1649318400-8125c-cv-emg-pose-train@2",
               stage="HandClawGraspFlicks", side="left", moving_hand="right", split="val")
    stem = row["session"] + "-recording-1_left"
    row["filename"] = stem
    ref = emg2pose.RecordingRef(f"emg2pose_data/{stem}.hdf5", stem)
    rng = np.random.default_rng(20261216)
    angles = rng.normal(0.5, 0.1, size=(16000, 20)).astype("f4")
    angles[9200] = 0.
    raw = _hdf5_bytes(angles)
    er, pr = tmp_path / "emg2pose", tmp_path / "emg2pose_pose"
    emg2pose.ingest_recording(io.BytesIO(raw), ref, er, row)
    emg2pose_pose.ingest_pose_recording(io.BytesIO(raw), ref, pr, row, zero_margin_samples=280, measure=False)
    mean, std = np.linspace(-1, 1, 20), np.linspace(.1, 1.2, 20)
    (pr / "pose_stats.json").write_text(json.dumps({"split": "train", "all": dict(mean=mean.tolist(), std=std.tolist()),
                                                   "joints": list(emg2pose_pose.JOINTS)}))
    states = {str(f): G.file_state(f) for root in (pr, er) for f in root.rglob("*")
              if f.is_file() and f.name != "pose_stats.json"}
    return row, er, P.PT.PoseStore(pr), states, P.loader.signed_config()


def test_sidecar_and_oracle_through_historical_ingest(recording):
    row, root, store, states, cfg = recording
    rec, view, blocks, valid = P.inspect_record(*recording)
    assert row["user"] == rec["user"]
    assert store.unprompted(view) and store.include_unprompted
    win = SimpleNamespace(start=4000, n_patches=160, trial=None)
    target, mask, sd = store.window({"dataset": "emg2pose"}, view, win, cfg.patch_ms)
    args = (win.start, len(view.arr), blocks, valid, store.mean_all, sd, target[6:154], mask[6:154])
    packed = P.verify_oracle(*args)
    assert (packed == 0).any() and np.any((packed > 0) & (packed < 31))
    with pytest.raises(ValueError, match="oracle patch target differs"):
        P.verify_oracle(win.start, len(view.arr), blocks[:, ::-1], *args[3:])
    with pytest.raises(ValueError, match="oracle patch target differs"):
        P.verify_oracle(win.start, len(view.arr), np.roll(blocks, 1, axis=0), *args[3:])
    G.verify_files(rec, content=True)
    metadata = Path(rec["files"]["metadata.json"]["path"])
    metadata.write_bytes(metadata.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        G.verify_files(rec, content=False)
    with pytest.raises(ValueError, match="bytes mismatch"):
        P.inspect_record(row, root, store, states, cfg)


def test_swapped_recording_metadata_and_bad_inode(recording):
    row, root, store, states, cfg = recording
    with pytest.raises(ValueError, match="sidecar identity"):
        P.inspect_record({**row, "stage": "other"}, root, store, states, cfg)
    path = next(iter(states))
    states[path]["inode"] += 1
    with pytest.raises(ValueError, match="inode mismatch"):
        P.inspect_record(row, root, store, states, cfg)


def test_c2_refuses_shifted_end_grid(recording, monkeypatch):
    _, view, blocks, valid = P.inspect_record(*recording)
    store = recording[2]
    win = SimpleNamespace(start=0, n_patches=160, trial=None)
    target, mask, sd = store.window({"dataset": "emg2pose"}, view, win, 25.)
    original = G.window_geometry
    def shifted(start, n):
        ends, patch = original(start, n)
        return ends + 10, patch
    monkeypatch.setattr(G, "window_geometry", shifted)
    with pytest.raises(ValueError, match="oracle patch (target|support) differs"):
        P.verify_oracle(0, len(view.arr), blocks, valid, store.mean_all, sd, target[6:154], mask[6:154])


def test_support_undefined_empty_singleton():
    bits = np.zeros((3, 148), np.uint8)
    bits[1, 0] = 3
    bits[2, :2] = 31
    s = P.support_report([dict(user="u")] * 3, bits, np.array([np.nan, 0.5, 1.]))["u"]
    assert s["all"]["undefined_pose_var"] == s["all"]["no_valid_patch"] == 1
    assert s["dynamic"]["selected"] == 2 and s["dynamic"]["one_valid_patch"] == 1
    assert s["dynamic"]["windows_for_centering"] == 1 and s["all"]["elements_after"] == 60
    assert s["dynamic"]["blocks_after"] == 12


def test_duplicate_csv_stem_refused(tmp_path):
    p = tmp_path / "metadata.csv"
    with p.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["user", "filename", "split", "session"])
        writer.writeheader()
        writer.writerows([dict(user="u1", filename="r.hdf5", split="val", session="s")] * 2)
    with pytest.raises(ValueError, match="ambiguous"):
        P.validation_rows(p)
