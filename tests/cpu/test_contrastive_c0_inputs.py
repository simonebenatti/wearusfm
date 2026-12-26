"""Small two-root corpus. All tests are local, without a real Slurm allocation."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import contrastive_c0_inputs as C
from wearusfm.data import pose_targets as PT


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    first, second, poses = (tmp_path / t for t in ("first", "second", "poses"))
    poses.mkdir()
    rows = []

    def make(dataset, subject, session, x, folder):
        folder.mkdir(parents=True)
        meta = {"shape": list(x.shape), "native_fs_hz": 2000 if dataset == "emg2pose" else 1000}
        raw = json.dumps(meta).encode()
        (folder / "metadata.json").write_bytes(raw)
        np.save(folder / "data_int16.npy", x)
        rows.append(dict(dataset=dataset, subject=subject, session=session, weight=1.,
                         split="pretraining", n_channels=x.shape[-1], n_samples=int(np.prod(x.shape[:-1])),
                         n_segments=x.shape[0] if x.ndim == 3 else 1,
                         sidecar_sha256=hashlib.sha256(raw).hexdigest()))

    emg = first / "emg2pose/u1/a"
    make("emg2pose", "u1", "a", np.arange(101 * 16, dtype=np.int16).reshape(101, 16), emg)
    target = poses / "u1/a"
    target.mkdir(parents=True)
    np.save(target / PT.POSE_FILE, np.zeros((10, 20), np.float16))
    np.save(target / PT.VALID_FILE, np.ones(10, bool))
    # No /s directory. Only the second root holds this subject.
    cap = second / "capgmyo/subj"
    make("capgmyo", "subj", "s", np.ones((3, 5, 8), np.int16, order="F"), cap)
    for i in range(7):
        make("other", "u2", str(i), np.zeros((17, 7), np.int16), second / "other/u2" / str(i))
    rows.extend([{**rows[0], "session": "never", "weight": 0.},
                 {**rows[0], "session": "outside", "split": "test"}])
    manifest = tmp_path / "manifest.json"
    C.jobs.write(manifest, {"columns": list(rows[0]), "rows": [list(r.values()) for r in rows]})
    inputs = {"manifest": manifest, "pose_stats": poses / PT.STATS_FILE,
              "window_seconds": tmp_path / "windows", "scales": tmp_path / "scales"}
    for key, path in inputs.items():
        if key != "manifest":
            C.jobs.write(path, {})
    history = {"roots": [str(first), str(second)], "inputs": {
        key: {"path": str(path), **C.jobs.identity(path)} for key, path in inputs.items()}}
    C.jobs.write(tmp_path / "benchmark_C0.job.json", history)
    monkeypatch.setattr(C.jobs.old, "HISTORICAL", tmp_path)
    monkeypatch.setattr(C.jobs, "recipe", lambda arm, end: {
        "datasets": None, "nested": None, "loader": {"pose_root": str(poses)}})
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    return SimpleNamespace(rows=rows, inputs=inputs, emg=emg, target=target, cap=cap,
                           first=first, second=second)


def check():
    return C.check_inputs("C0", 39237)


def test_pinned_input_schema():
    h = C.jobs.read(C.jobs.old.HISTORICAL / "benchmark_C0.job.json")
    cfg = C.jobs.recipe("C0", 39237)
    assert set(h["inputs"]) == {"manifest", "window_seconds", "pose_stats", "scales"}
    assert Path(h["inputs"]["pose_stats"]["path"]) == Path(cfg["loader"]["pose_root"]) / PT.STATS_FILE


def test_preflight_inputs_sampling_and_evidence(corpus):
    d = check()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert (d["sessions"], d["pose_sessions"], d["arrays"]) == (9, 1, 11)
    assert d["sessions_by_dataset"] == {"emg2pose": 1, "capgmyo": 1, "other": 7}
    assert d["elapsed_s"] >= d["scan_s"] > 0
    assert d["workers"] == 8
    samples = d["sampling"]["sessions"]
    assert Counter(s["dataset"] for s in samples) == {"emg2pose": 1, "capgmyo": 1, "other": 3}
    assert {s["session_sha256"] for s in samples} == C._sample(corpus.rows[:-2][::-1])
    assert [a["name"] for a in samples[0]["arrays"]] == ["data_int16.npy", PT.POSE_FILE, PT.VALID_FILE]
    assert all(a["elapsed_s"] >= a["read_s"] >= 0 for s in samples for a in s["arrays"])
    assert samples[1]["arrays"][0]["fortran"] is True
    assert d["metadata_and_header_inventory_sha256"] == check()["metadata_and_header_inventory_sha256"]


@pytest.mark.parametrize("arm,end", [("CN", 39237), ("CR", 39237), ("C0", 49046), ("C0", 39237.)])
def test_one_cell_only(arm, end):
    with pytest.raises(ValueError, match="only for C0"):
        C.check_inputs(arm, end)


def test_no_scan_on_login(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="allocation"):
        check()


@pytest.mark.parametrize("name", ["manifest", "window_seconds", "scales", "pose_stats"])
def test_sha(corpus, name):
    corpus.inputs[name].write_bytes(b"changed")
    with pytest.raises(ValueError, match="input file differs"):
        check()


def test_priority_and_sidecar_sha(corpus):
    wrong = corpus.first / "capgmyo/subj"
    wrong.mkdir(parents=True)
    (wrong / "metadata.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="metadata.json differs"):
        check()


@pytest.mark.parametrize("where,name,shape,dtype,match", [
    ("emg", "data_int16.npy", (101, 8), np.int16, "EMG shape"),
    ("emg", "data_int16.npy", (100, 16), np.int16, "EMG shape"),
    ("emg", "data_int16.npy", (101, 16), np.uint16, "wrong dtype"),
    ("cap", "data_int16.npy", (5, 3, 8), np.int16, "EMG shape"),
    ("target", PT.POSE_FILE, (11, 20), np.float16, "expected shape"),
    ("target", PT.POSE_FILE, (10, 19), np.float16, "expected shape"),
    ("target", PT.POSE_FILE, (10, 20), np.float32, "wrong dtype"),
    ("target", PT.VALID_FILE, (10, 1), bool, "expected shape"),
    ("target", PT.VALID_FILE, (9,), bool, "expected shape"),
    ("target", PT.VALID_FILE, (10,), np.uint8, "wrong dtype")])
def test_header_mutations(corpus, where, name, shape, dtype, match):
    np.save(getattr(corpus, where) / name, np.zeros(shape, dtype=dtype))
    with pytest.raises(ValueError, match=match):
        check()


@pytest.mark.parametrize("change", ["truncate", "append", "empty", "missing", "fifo", "header"])
def test_bad_files_outside_sample_still_stop(corpus, change):
    sampled = C._sample(corpus.rows[:-2])
    row = next(r for r in corpus.rows if r["dataset"] == "other" and C._key(r) not in sampled)
    p = corpus.second / "other/u2" / row["session"] / "data_int16.npy"
    if change in ("missing", "fifo"):
        p.unlink()
        if change == "fifo":
            os.mkfifo(p)
    else:
        raw = p.read_bytes()
        p.write_bytes({"truncate": raw[:-1], "append": raw + b"x", "empty": b"", "header": b"broken!"}[change])
    with pytest.raises(ValueError, match="session"):
        check()


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_sample_bytes_and_npy_format(tmp_path, version):
    p = tmp_path / "data_int16.npy"
    x = np.arange(131072, dtype=np.int16).reshape(-1, 4)
    with p.open("wb") as stream:
        np.lib.format.write_array(stream, x, version=version)
    header, probe = C._array(p, np.int16, True)
    b = x.tobytes()
    assert header["bytes"] == header["offset"] + len(b)
    expected = b[:65536] + b[98304:163840] + b[-65536:]
    assert probe["payload_sample_sha256"] == hashlib.sha256(expected).hexdigest()


def test_short_read_never_succeeds(tmp_path):
    p = tmp_path / "partial"
    p.write_bytes(b"short")
    with p.open("rb") as stream, pytest.raises(ValueError, match="short payload read"):
        C._probe(stream, 0, 100)
