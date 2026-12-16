"""Common time grid, patch reduction and file identities for the paired panel."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def window_geometry(start, n_samples):
    """Absolute ends of every forward (including EMA warmup) and cropped patch IDs."""
    require(start >= 0 and start + 8000 <= n_samples, f"window outside recording: {start}, {n_samples}")
    # e = 10*j+9, e-255 >= start. The last center is < start+154*50.
    first_j = (start + 255 - 9 + 9) // 10
    stop_j = (start + 154 * 50 - 5 + 9) // 10
    j = np.arange(first_j, stop_j, dtype=np.int64)
    ends = j * 10 + 9
    patch = np.maximum((10 * j + 5 - start) // 50 - 6, -1)
    return ends, patch


def _crop_slots(ends, patch):
    require(ends.ndim == 1 and patch.shape == ends.shape, "endpoint/patch shapes differ")
    require(np.all(ends % 10 == 9) and np.all(np.diff(ends) == 10), "ends off the native block grid")
    central = patch >= 0
    require(np.array_equal(patch[central], np.repeat(np.arange(148), 5)), "incomplete or reordered crop")
    return central


def pack_blocks(ends, patch, pose_valid):
    central = _crop_slots(ends, patch)
    j = (ends[central] - 9) // 10
    require(pose_valid.ndim == 1 and pose_valid.dtype == bool and 0 <= j[0] and j[-1] < len(pose_valid),
            "crop outside pose validity grid")
    return np.packbits(pose_valid[j].reshape(148, 5), axis=1, bitorder="little")[:, 0]


def endpoint_valid(ends, patch, blocks_row):
    central = _crop_slots(ends, patch)
    require(blocks_row.dtype == np.uint8 and blocks_row.shape == (148,) and np.all(blocks_row < 32),
            "expected one five-bit support mask per crop patch")
    valid = np.zeros(len(ends), dtype=bool)
    valid[central] = np.unpackbits(blocks_row[:, None], axis=1, count=5, bitorder="little").ravel().astype(bool)
    return valid


def reduce_patches(outputs, patch, valid):
    """Average FP64 block predictions within each valid patch. Never imputes empty patches."""
    require(outputs.shape == (len(patch), 20) and valid.shape == patch.shape and valid.dtype == bool,
            "network output/patch/support shapes differ")
    require(np.all((patch[valid] >= 0) & (patch[valid] < 148)), "valid endpoint outside central crop")
    require(np.isfinite(outputs[valid]).all(), "nonfinite endpoint on expected support")
    total = np.zeros((148, 20), dtype=np.float64)
    np.add.at(total, patch[valid], outputs[valid].astype(np.float64))
    count = np.bincount(patch[valid], minlength=148)
    return np.divide(total, count[:, None], where=count[:, None] > 0, out=np.full_like(total, np.nan))


def file_state(path):
    stat = Path(path).stat()
    return dict(bytes=stat.st_size, inode=stat.st_ino, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_pin(path, expected=None):
    before = file_state(path)
    sha = digest(path)
    require(before == file_state(path), f"file changed during hashing: {path}")
    for key, value in (expected or {}).items():
        if key in before or key == "sha256":
            require((sha if key == "sha256" else before[key]) == value, f"{key} mismatch: {path}")
    return {"path": str(path), "sha256": sha, **before}


def check_pin(pin, *, content):
    path = pin["path"]
    if content:
        file_pin(path, pin)
    else:
        require(all(pin[k] == v for k, v in file_state(path).items()), f"file changed: {path}")


def verify_files(record, *, content=True):
    for pin in record["files"].values():
        check_pin(pin, content=content)


def verified_artifact(directory, manifest, name):
    """Verify a relocatable member of the completed preflight bundle."""
    path = Path(directory) / name
    pin = manifest["artifacts"][name]
    file_pin(path, {"bytes": pin["bytes"], "sha256": pin["sha256"]})
    return path
