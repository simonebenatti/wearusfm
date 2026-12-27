"""P4 data boundaries and an independent EMG/pose replay on synthetic files."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.pose_p4 import data as D
from test_ingest_emg2pose_pose import _hdf5_bytes
from wearusfm.ingest import emg2pose, emg2pose_pose
from wearusfm.ingest.common import montage_to_dict


def _row(user, i=0, split="train"):
    return dict(user=user, session="fixed", side="left", moving_hand="both", stage="open",
                filename=f"record-{i}-{user}_left", split=split, held_out_user=str(split == "val"),
                held_out_stage=str(split == "test"))


def test_split_caps_before_reading_any_signals():
    rows = [_row(str(u), i) for u in range(16) for i in range(23)]
    rows += [_row("0", 25, "test"), _row("val", split="val")]
    pick = D._split(rows)
    assert D._split(rows[::-1]) == pick
    users = {k: {r["user"] for _, r in v} for k, v in pick.items()}
    assert len(users["dev"]) == 12 and len(users["fit"]) == 4 and users["dev"].isdisjoint(users["fit"])
    assert len(pick["fit"]) == 64 and len(pick["dev"]) == 192
    for part in pick.values():
        assert all(r["split"] == "train" for _, r in part)
    with pytest.raises(ValueError, match="user overlap"):
        D._split(rows + [_row("0", 30, "val")])
    with pytest.raises(ValueError, match="held-out"):
        D._split(rows + [dict(_row("0", 31), held_out_stage="True")])


def _tree(row):
    user, stem = row["user"], row["filename"]
    out = D.EMG / ("u" + user) / stem
    out.mkdir(parents=True)
    view = emg2pose.build_montage_metadata(user, stem, row["side"])
    n = 16000
    np.save(out / "data_int16.npy", np.random.default_rng(42).integers(-100, 100, (n, 16), dtype=np.int16))
    ref = emg2pose.RecordingRef(member=f"emg2pose_data/{stem}.hdf5", stem=stem)
    meta = dict(montage=montage_to_dict(view, [True]*16), int16_scale=50.0, native_fs_hz=2000,
                shape=[n, 16], csv_row=row, source_member=ref.member)
    (out / "metadata.json").write_text(json.dumps(meta))
    angles = np.ones((n, 20), np.float32)*.625
    angles[4000:4200] = 0
    emg2pose_pose.ingest_pose_recording(io.BytesIO(_hdf5_bytes(angles)), ref, D.POSE, row,
                                        zero_margin_samples=280, measure=False)


@pytest.fixture()
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "EMG", tmp_path / "emg2pose")
    monkeypatch.setattr(D, "POSE", tmp_path / "emg2pose_pose")
    monkeypatch.setattr(D, "CSV", tmp_path / "metadata.csv")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    D.POSE.mkdir()
    stats = D.POSE / "pose_stats.json"
    stats.write_text(json.dumps(dict(split="train", joints=list(D.JOINTS),
                                     all=dict(mean=[.125]*20, std=[.25]*20))))
    monkeypatch.setattr(D, "STATS_SHA", hashlib.sha256(stats.read_bytes()).hexdigest())
    rows = [_row("abc"), _row("def"), _row("val", split="val"), _row("abc", i=42, split="test")]
    with D.CSV.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(D, "CSV_SHA", D.G.digest(D.CSV))
    monkeypatch.setattr(D, "_catalog", lambda: D._split(D._csv_rows(), n_dev=1))
    for row in rows[:2]:
        _tree(row)
    return rows


def test_index_replay_training_and_packed_forward(dataset, tmp_path):
    fit, dev = D.training_sets()
    path = tmp_path / "index.json"
    D.save_index(fit, dev, path)
    fit2, dev2 = D.load_index(path)
    assert fit.audit == fit2.audit and dev.audit == dev2.audit
    assert set(fit.users).isdisjoint(dev.users)
    examples = [fit2[0], dev2[0]]
    batch = D.collate(examples)
    assert batch["emg"].shape == (2, 16, 8000)
    assert batch["valid"].shape == (2, 160) and not batch["valid"].all()
    assert batch["target"].shape == (2, 160, 20)
    assert (batch["target"][batch["valid"]] == .625).all()
    inp = D.model_inputs(batch, "cpu")
    assert inp.fs == [2000., 2000.] and inp.counts == [16, 16] and inp.qc_valid.shape == (32,)
    for i, ds in enumerate((fit, dev)):
        rec = ds.records[0]
        view = D.L.SessionView.open(Path(rec["files"]["metadata.json"]["path"]).parent, True)
        scale = D.L.estimate_session_scale(view, D.CONFIG, np.random.default_rng([20261026, rec["ri"]]))
        w = D.PE.fixed_windows(view, D.CONFIG, 10, 4., 20261026)[0]
        x = D.L.read_window(view, None, w.start, w.stop, w.span, D.CONFIG) / np.float32(scale)
        np.testing.assert_array_equal(inp.signals[i].numpy(), x)
    with pytest.raises(FileExistsError):
        D.save_index(fit, dev, path)


def test_refuse_mutated_or_missing_train_data(dataset, tmp_path):
    fit, dev = D.training_sets()
    path = tmp_path / "index.json"
    D.save_index(fit, dev, path)
    obj = json.loads(path.read_bytes())
    obj["fit"], obj["dev"] = obj["dev"], obj["fit"]
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="partition"):
        D.load_index(path)
    pose = Path(fit.records[0]["files"]["pose_meta.json"]["path"])
    metadata = json.loads(pose.read_bytes())
    metadata["split"] = "test"
    pose.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="file changed"):
        fit[0]
    with pytest.raises(ValueError, match="sidecar"):
        D.training_sets()
    pose.unlink()
    with pytest.raises(FileNotFoundError):
        D.training_sets()


def test_val_hash_guard_uses_only_emg_and_native_ri(dataset):
    paths = D._paths(dataset[0])
    record = dict(files={k: D.G.file_pin(paths[k]) for k in ("data_int16.npy", "metadata.json")})
    view = D._view(record)
    expected = D.L.estimate_session_scale(view, D.CONFIG, np.random.default_rng([20261026, 19]))
    assert D._val_record((19, record, True))["scale"] == expected
    assert D._val_record((19, record, False))["scale"] is None
    # Size and paths match. A single bit in the raw EMG must still trip the hash guard.
    with Path(paths["data_int16.npy"]).open("r+b") as f:
        f.seek(-1, 2)
        b = f.read(1)[0]
        f.seek(-1, 2)
        f.write(bytes([b ^ 1]))
    with pytest.raises(ValueError, match="sha256"):
        D._val_record((19, record, False))


def test_pins_match_historical_inputs():
    manifest = D.panel._anchor("preflight/manifest.json")
    assert manifest["inputs"]["csv"]["sha256"] == D.CSV_SHA
    assert manifest["inputs"]["pose_stats"]["sha256"] == D.STATS_SHA
    assert manifest["historical_extraction"]["files"] == 9750
    active = {r["recording"] for r in manifest["rows"]}
    assert len(active) == 1923 and len(manifest["records"]) - len(active) == 27
    assert str(D.EMG) == manifest["emg_root"] and str(D.POSE) == manifest["pose_root"]
