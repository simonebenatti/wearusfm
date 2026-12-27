"""P4 offline EMG. Train/dev are indexed without opening validation arrays.

The val route runs only after selection. It uses the official P1 order, original
train scaling, P1 target cache and freshly hashed EMG. No test file is opened.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.real_pose_paired import geometry as G
from scripts.trajectory_pose import panel
from wearusfm.data import pose_targets as PT, pretraining_loader as L
from wearusfm.harness import pose_eval as PE
from wearusfm.ingest.emg2pose import _SAFE_RE
from wearusfm.ingest.emg2pose_pose import JOINTS, ZERO_ATOL
from wearusfm.model import channel_codes as CC
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.fm import ModelInputs
from wearusfm.model.local_encoder import sets_to_tensors

CSV = Path("/leonardo_work/IscrB_WearUsFM/data/raw/emg2pose_mini/emg2pose_metadata.csv")
CSV_SHA = "0e7ad04a79a0f162385d22ec8d6f43af9b8360978ca11ef9d601bbf9594b09e6"
EMG = Path("/leonardo_scratch/large/userexternal/sbenatti/data/processed/emg2pose")
POSE = EMG.with_name("emg2pose_pose")
STATS_SHA = "757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e"
CONFIG = L.signed_config()
INDEX = "pose-p4-index-v1"
require = G.require


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _rank(s):
    return hashlib.sha256(("pose-p4:20261227:" + s).encode()).digest()


def _csv_rows():
    raw = CSV.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CSV_SHA, "official CSV identity")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def _split(rows, n_dev=12, cap=16):
    """First select users, then cap recordings before eligibility checks."""
    train = sorted((r for r in rows if r["split"] == "train"),
                   key=lambda r: (r["user"], r["session"], Path(r["filename"]).stem))
    stems = [Path(r["filename"]).stem for r in rows]
    require(len(stems) == len(set(stems)), "ambiguous recording stem")
    by_user = defaultdict(list)
    for ri, row in enumerate(train):
        require(row["held_out_user"] == row["held_out_stage"] == "False", "held-out record in train")
        by_user[row["user"]].append((ri, row))
    require(by_user.keys().isdisjoint(r["user"] for r in rows if r["split"] == "val"),
            "train/val user overlap")
    users = sorted(by_user, key=_rank)
    require(0 < n_dev < len(users), "empty fit or internal dev partition")
    return {name: sorted(pair for u in group for pair in sorted(
        by_user[u], key=lambda x: _rank(u + "/" + Path(x[1]["filename"]).stem))[:cap])
        for name, group in (("fit", users[n_dev:]), ("dev", users[:n_dev]))}


def _catalog():
    rows = _csv_rows()
    parts = _split(rows)
    require(sum(r["split"] == "train" for r in rows) == 17136 and
            [len(parts[k]) for k in ("fit", "dev")] == [2334, 192] and
            [len({r["user"] for _, r in parts[k]}) for k in ("fit", "dev")] == [146, 12],
            "train selection cardinality")
    return parts


def _store():
    store = PT.PoseStore(POSE, cache=8, include_unprompted=True)
    require(store.stats_sha256 == STATS_SHA and store.stats["split"] == "train" and
            not store.per_side and store.stats["joints"] == list(JOINTS), "pose training statistics")
    return store


def _paths(row):
    relative = Path("u" + _SAFE_RE.sub("_", row["user"])) / _SAFE_RE.sub("_", Path(row["filename"]).stem)
    return {f: str(base / relative / f) for base, names in (
        (EMG, ("metadata.json", "data_int16.npy")), (POSE, (PT.META_FILE, PT.POSE_FILE, PT.VALID_FILE)))
        for f in names}


def _view(record):
    meta = record["files"]["metadata.json"]
    return L.SessionView.open(Path(meta["path"]).parent, CONFIG.split_at_gaps, meta["sha256"])


def _windows(view):
    return PE.fixed_windows(view, CONFIG, 10, 4.0, PE.SEED_WINDOWS)


def _scale(view, ri):
    return float(L.estimate_session_scale(view, CONFIG, np.random.default_rng([PE.SEED_WINDOWS, ri])))


def _inspect(pair):
    ri, row = pair
    require(row["split"] == "train", "nontrain record")
    record = dict(ri=ri, csv=row, files={f: G.file_pin(p) for f, p in _paths(row).items()})
    view = _view(record)
    meta = json.loads(Path(record["files"][PT.META_FILE]["path"]).read_bytes())
    stem = Path(row["filename"]).stem
    require(view.meta["csv_row"] == row == meta["csv_row"] and meta["user"] == row["user"] and
            meta["stem"] == stem == Path(view.meta["source_member"]).stem and
            meta["source_member"] == view.meta["source_member"] and
            all(meta[k] == row[k] for k in ("moving_hand", "split", "side")), f"sidecar identity {stem}")
    mont = view.montage
    channels = [c["sensor_coords"]["channel_index"] for g in mont["groups"] for c in g["channels"]]
    require(mont["dataset_name"] == "emg2pose" and mont["subject_id"] == "emg2pose_u" + row["user"]
            and mont["session_id"] == stem and channels == list(range(16)), "montage identity")
    n = len(view.arr)
    require(view.fs == meta["native_fs_hz"] == 2000 and n == meta["n_samples"] and
            view.arr.dtype == np.int16 and view.arr.shape == (n, 16) and view.meta["shape"] == [n, 16]
            and np.ndim(view.scale) == 0 and np.isfinite(view.scale) and view.scale > 0, "EMG geometry")
    store = _store()
    blocks, valid = store.entry(view)
    require(blocks.shape == (n // 10, 20) and blocks.dtype == np.float16 and valid.dtype == bool
            and meta["n_blocks"] == len(blocks) and meta["n_valid_blocks"] == int(valid.sum())
            and meta["joints"] == list(JOINTS) and meta["block_samples"] == 10 and meta["pose_fs_hz"] == 200
            and meta["zero_margin_samples"] == 280 and meta["zero_atol"] == ZERO_ATOL, "pose grid")
    wins = _windows(view)
    kept = []
    for w in wins:
        y, mask, _ = store.window({"dataset": "emg2pose"}, view, w, CONFIG.patch_ms)
        require(np.isfinite(y[mask]).all(), "invalid train pose")
        if mask[panel.CROP].any():
            kept.append([int(w.start), *map(int, w.span)])
    record.update(windows=kept, proposed=len(wins), scale=_scale(view, ri) if kept else None)
    G.verify_files(record, content=False)
    return record


def _map(fn, iterable):
    workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, iterable))


def _check_record(rec, pair):
    ri, row = pair
    require(rec["ri"] == ri and rec["csv"] == row and row["split"] == "train", "wrong index partition")
    require({k: p["path"] for k, p in rec["files"].items()} == _paths(row), "changed source path")
    G.verify_files(rec, content=False)
    require(len(rec["windows"]) <= rec["proposed"] <= 10, "window count")
    if rec["windows"]:
        require(np.isfinite(rec["scale"]) and rec["scale"] > 0, "invalid session scale")
    end = 0
    for start, left, right in rec["windows"]:
        require(start % 400 == 0 and max(left, end) <= start and start + 8000 <= right, "window geometry")
        end = start + 8000


def _rad(x, mean, std):
    return np.multiply(x, std, dtype=np.float64) + mean


class _Dataset(torch.utils.data.Dataset):
    def __init__(self, split, records, rows, store):
        self.split, self.records, self.rows = split, records, rows
        self.mean, self.std = store.mean_all, store.std_all
        self.store = store
        self.users = np.asarray([row["user"] for row in rows])
        self.audit = dict(split=split, users=sorted(set(self.users.tolist())), windows=len(rows),
                          recordings=len(records), csv_sha256=CSV_SHA, stats_sha256=STATS_SHA,
                          rows_sha256=_digest(rows), records_sha256=_digest(records))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        rec = self.records[row["recording"]]
        G.verify_files(rec, content=False)
        view = _view(rec)
        start = row["start"]
        span = tuple(row["span"]) if self.split != "val" else next(
            (a, b) for _, a, b, _ in view.spans if a <= start and start + 8000 <= b)
        x = L.read_window(view, None, start, start + 8000, span, CONFIG) / np.float32(rec["scale"])
        require(x.shape == (16, 8000) and np.isfinite(x).all(), "invalid EMG")
        if self.split == "val":
            target, valid = self.target_rad[i], self.valid[i]
        else:
            t, m, _ = self.store.window({"dataset": "emg2pose"}, view,
                                        L.Window(None, start, start + 8000, span, 160), CONFIG.patch_ms)
            target, valid = _rad(t, self.mean, self.std), m[:, 0]
            require(valid[panel.CROP].any() and np.isfinite(target[valid]).all(), "invalid training target")
        G.verify_files(rec, content=False)
        return dict(emg=x, target=target, valid=valid, user=row["user"], index=i, montage=view.montage)


def _training_part(name, records, selected):
    require(len(records) == len(selected), "missing train recordings")
    rows = []
    for j, (rec, pair) in enumerate(zip(records, selected)):
        _check_record(rec, pair)
        for start, a, b in rec["windows"]:
            rows.append(dict(user=rec["csv"]["user"], stem=Path(rec["csv"]["filename"]).stem,
                             recording=j, start=start, span=[a, b]))
    require({r["user"] for r in rows} == {r["user"] for _, r in selected}, "user missing train support")
    dataset = _Dataset(name, records, rows, _store())
    dataset.audit["proposed_windows"] = sum(r["proposed"] for r in records)
    return dataset


def training_sets():
    """Hash the chosen train sources once. Any missing selected file stops the run."""
    return tuple(_training_part(k, _map(_inspect, selected), selected) for k, selected in _catalog().items())


def save_index(fit, dev, path):
    with Path(path).open("x") as f:
        json.dump({"schema": INDEX, "fit": fit.records, "dev": dev.records}, f, allow_nan=False, separators=(",", ":"))


def load_index(path):
    """Caller checks the index digest against the receipt before loading."""
    obj = json.loads(Path(path).read_bytes())
    require(obj["schema"] == INDEX, "index schema")
    return tuple(_training_part(k, obj[k], selected) for k, selected in _catalog().items())


def _val_record(item):
    ri, record, active = item
    files = {}
    for key in ("metadata.json", "data_int16.npy"):
        old = record["files"][key]
        files[key] = G.file_pin(old["path"], {f: old[f] for f in ("bytes", "sha256")})
    # 27 of the archived 1,950 recordings produced no window. Some have
    # no continuous second for scale estimation. Keep their original indices
    # for the RNG of subsequent recordings and verify their hashes too.
    return dict(files=files, scale=_scale(_view({"files": files}), ri) if active else None)


def validation_set():
    """Only call after internal selection. Recover P1 targets, weights and teacher exactly."""
    manifest = panel._anchor("preflight/manifest.json")
    store = _store()
    pin = manifest["inputs"]["cache_val"]
    path = Path(pin["path"])
    panel._verify(path, pin)
    rows, target, teacher, valid, _ = panel._native(path, manifest, store.mean_all, store.std_all)
    with np.load(path, allow_pickle=False) as archive:
        pose_var = archive["pose_var"]
    panel._check_npy(pose_var, manifest["artifacts"]["pose_var.npy"], "pose_var")
    require(len(rows) == 18548 and len(manifest["records"]) == 1950 and len(manifest["users"]) == 15,
            "validation support")
    active = {r["recording"] for r in rows}
    require(len(active) == 1923, "unexpected validation recording count")
    records = _map(_val_record, ((ri, r, ri in active) for ri, r in enumerate(manifest["records"])))
    val = _Dataset("val", records, rows, store)
    val.target_rad = _rad(target, val.mean, val.std)
    val.teacher_rad = _rad(teacher, val.mean, val.std)
    val.pose_var, val.valid = pose_var, valid
    val.audit.update(cache_sha256=pin["sha256"], manifest_sha256=panel.PINS["preflight/manifest.json"])
    return val


def collate(items):
    montages = [x["montage"] for x in items]
    layouts = [CC.layout_from_montage(m) for m in montages]
    sets = CC.pack_attention_sets([CC.attention_sets(layout, CONFIG.k_neighbors) for layout in layouts])
    codes = CC.pack_codes([CC.anatomy_codes(m) for m in montages])
    return dict(emg=torch.from_numpy(np.stack([x["emg"] for x in items])),
                valid=torch.from_numpy(np.stack([x["valid"] for x in items])),
                target=torch.from_numpy(np.stack([x["target"] for x in items])),
                index=torch.tensor([x["index"] for x in items]), user=[x["user"] for x in items],
                codes=codes_to_tensors(codes), sets=sets_to_tensors(sets),
                qc_valid=torch.from_numpy(np.concatenate([layout.qc_valid for layout in layouts])))


def model_inputs(batch, device):
    """Keep labels, calibration and user IDs outside the FM input."""
    n = len(batch["emg"])
    return ModelInputs(list(batch["emg"].to(device).unbind(0)), [2000.] * n,
                       {k: v.to(device) for k, v in batch["codes"].items()},
                       {k: v.to(device) for k, v in batch["sets"].items()}, [16] * n, batch["qc_valid"].to(device))
