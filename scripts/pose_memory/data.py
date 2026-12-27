"""Pinned T100-G 49,046 teacher observations for cross-window memory.

The archive order is preserved for evaluation. Chains reference original row
indices. Neither target availability nor values determine the chain boundaries.
"""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/consolidation_long_20261105/49046/pose")
PATHS = {s: ROOT / s / (s + ".npz") for s in ("train", "val")}
# LONG-G49046-pose-{train,val}-20261105 receipts. The WORK copies have the
# same digests as the original SCRATCH extractions.
SIZES = {"train": 474412856, "val": 4593977338}
SHA256 = {
    "train": "30c0b50d09fa55e39085e547e923593378e490e86f1b70c1e1ffe8bfdd1eec7e",
    "val": "36bab32e5a53cf73640f3ee567404a5a70aa8ecbcb27ce843f24666e4804ce4f",
}
META_SHA = {
    "train": "b270cdd3070a7b2381bfb5bb01a17458283df3932502dae4e11bacc8b6d9f337",
    "val": "960c8328c8ef972643eec0a59676ec408ed5826a4de62ea80885a47eaa93280a",
}
# SHA256 of compact JSON of sorted unique users in
# tests/cpu/data/pose_temponet_cache_users_20261120.json.
USERS_SHA = {
    "train": "feb83d726857c1b89ec6d6cc4974308d788181af22d779b3a75d3e9043b678bc",
    "val": "af929b30692899228eda9ad3bdbfe47f9cbe7348de4132bacb2051d973eb88dc",
}
COUNTS = {"train": (1907, 40, 200), "val": (18548, 15, 1950)}
STATS = "757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e"
IDENTITY = {
    "checkpoint_step": 49046, "which": "teacher", "per_side": False,
    "checkpoint_sha256": "bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490",
    "code_sha": "7d276c98fc54d66dab1226226eb6c5e447422c69",
    "source_sha256": "1ca7aead5cd48a1fd9ff398338d80f2471a8d4041ccc0ac7fcdb3c3c03d0b1e1",
    "recipe_sha256": "b2356a8e09fd7bc560a2a677c2c93f8446afcff96254c91454452c937f865422",
    "checkpoint_pose_stats_sha256": STATS, "pose_stats_sha256": STATS,
    "window_s": 4.0, "n_windows": 10, "seed": 20261026,
}
CROP = slice(6, 154)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def chains(meta):
    """Partition rows into chronologically contiguous runs, including singletons."""
    groups = defaultdict(list)
    identities = set()
    for i, row in enumerate(meta):
        start, rec = row["start"], row["recording"]
        _require(type(start) is int and start >= 0 and type(rec) is int and rec >= 0
                 and row["fs"] == 2000 and row["n_patches"] == 160, "invalid 4 s geometry")
        key = (row["user"], row["side"], row["session"], row["stem"], rec)
        _require(all(isinstance(x, str) and x for x in key[:4]), "missing recording identity")
        identity = (row["user"], row["stem"], start)
        _require(identity not in identities, "duplicate window")
        identities.add(identity)
        groups[key].append((start, i))
    result = []
    for key in sorted(groups):
        previous = None
        for start, i in sorted(groups[key]):
            if previous is not None:
                _require(start >= previous + 8000, "overlap within recording")
            if previous is None or start != previous + 8000:
                result.append([])
            result[-1].append(i)
            previous = start
    return result


def _features(lat, n):
    _require(lat.shape == (n, 160, 384) and lat.dtype == np.float16, "post latent geometry")
    out = np.empty((n, 8, 384), dtype=np.float32)
    for start in range(0, n, 128):
        batch = lat[start:start + 128]
        _require(np.isfinite(batch).all(), "non-finite encoder feature")
        out[start:start + len(batch)] = batch.reshape(-1, 8, 20, 384).mean(axis=2, dtype=np.float32)
    return out


def _residual(target, pred, mask, std, n):
    _require(target.shape == pred.shape == mask.shape == (n, 160, 20)
             and target.dtype == pred.dtype == std.dtype == np.float32
             and mask.dtype == bool and std.shape == (n, 20), "pose geometry")
    _require(np.all(mask == mask[:, :, :1]), "unequal joint support")
    _require(np.isfinite(std).all() and (std > 0).all() and (std == std[:1]).all(),
             "expected common training scales")
    valid = mask[:, CROP, 0].copy()
    error = np.zeros((n, 148, 20), dtype=np.float64)
    for start in range(0, n, 256):
        block = slice(start, start + 256)
        _require(np.isfinite(pred[block]).all() and np.isfinite(target[block][mask[block]]).all(),
                 "non-finite supported angles")
        # Native model and targets share a train-only mean. It cancels.
        np.subtract(target[block, CROP], pred[block, CROP], dtype=np.float64,
                    out=error[block], where=valid[block, :, None])
        error[block] *= std[block, None, :]
        np.rad2deg(error[block], out=error[block])
    return error, valid


def _decode(archive, split):
    n, users, recs = COUNTS[split]
    cfg = json.loads(str(archive["config_json"]))
    expected = dict(IDENTITY, split=split)
    _require(all(cfg.get(k) == v for k, v in expected.items()) and cfg["per_side"] is False
             and archive["has_head"].item() is True and archive["dim"].item() == 384
             and archive["n_recordings"].item() == recs, "unexpected checkpoint or split")
    rows = json.loads(str(archive["meta_json"]))
    _require(len(rows) == n and _digest(rows) == META_SHA[split], "metadata or row order differs")
    series = chains(rows)
    _require(all(r["start"] % 400 == 0 and r["recording"] < recs for r in rows), "invalid start or recording")
    ids = np.asarray([r["user"] for r in rows])
    unique = sorted(set(ids.tolist()))
    _require(len(unique) == users and _digest(unique) == USERS_SHA[split], "wrong user set")
    available = archive["key_time_valid"]
    _require(available.shape == (n, 160) and available.dtype == bool and available.all(), "incomplete latent time")
    # Read only one depth. Free the 2.12 GiB FP16 val array before reading
    # predictions and targets. Eight bins cover the entire observed EMG.
    features = _features(archive["lat"], n)
    error, valid = _residual(archive["target"], archive["pred"], archive["mask"], archive["std"], n)
    counts = valid.sum(axis=1) * 20
    sums = np.array([np.abs(e).sum() for e in error])
    _require(all(counts[ids == u].sum() > 0 for u in unique), "user without targets")
    macro = float(np.mean([sums[ids == u].sum() / counts[ids == u].sum() for u in unique]))
    if split == "val":
        _require((int(counts.sum()), int((counts > 0).sum())) == (41195100, 16647)
                 and abs(macro - 14.158627904736402) < 1e-8, "historical val parity")
    audit = dict(split=split, cache_sha256=SHA256[split], checkpoint_sha256=IDENTITY["checkpoint_sha256"],
                 metadata_sha256=META_SHA[split], users_sha256=USERS_SHA[split], users=users,
                 windows=n, supported_windows=int((counts > 0).sum()), valid_angles=int(counts.sum()),
                 source_recordings=recs, native_macro_mae_deg=macro, chains=len(series),
                 chain_lengths={str(k): v for k, v in sorted(Counter(map(len, series)).items())},
                 adjacent_pairs=n - len(series))
    return dict(meta=rows, features=features, error=error, valid=valid, audit=audit)


def _stat(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def load(split):
    """Only the two reviewed WORK archives are admissible, never official test."""
    _require(split in ("train", "val"), "invalid split")
    path = PATHS[split]
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        _require(before.st_size == SIZES[split], "unexpected cache size")
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
        _require(h.hexdigest() == SHA256[split], "cache SHA256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            result = _decode(archive, split)
        _require(_stat(before) == _stat(os.fstat(stream.fileno())) == _stat(path.stat()), "cache changed")
    return result
