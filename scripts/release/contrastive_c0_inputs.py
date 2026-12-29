"""Compute-node integrity check for C0 recovery or an explicit remaining segment.

One pass in manifest order, with bounded I/O concurrency. Authenticate metadata and
check every eligible NPY header and length. Only the deterministic sample reads
payload slices. Neither this nor a successful run certifies future availability.
The calling controller owns the deadline for the entire check.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time

import numpy as np

from release import contrastive_extension_jobs as jobs
from wearusfm.data import pose_targets as PT

PER_DATASET = 3
CHUNK = 64 * 1024
WORKERS = 8


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _key(row):
    return _digest([row["dataset"], row["subject"], row["session"]])


def _sample(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(_key(row))
    return {key for group in groups.values() for key in sorted(group)[:PER_DATASET]}


def _probe(stream, offset, size):
    """Read disjoint head, middle and tail slices, or the whole payload if small."""
    start = time.monotonic()
    ranges = [(0, size)] if size <= 3 * CHUNK else [(i, CHUNK) for i in (0, (size - CHUNK) // 2, size - CHUNK)]
    digest = hashlib.sha256()
    for pos, length in ranges:
        stream.seek(offset + pos)
        data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"{stream.name}: short payload read at {pos}")
        digest.update(data)
    return {"ranges": [list(r) for r in ranges], "payload_sample_sha256": digest.hexdigest(), "read_s": time.monotonic() - start}


def _array(path, dtype, sample):
    start = time.monotonic()
    # Do not map the payload. fstat on the open fd covers the old stat check.
    # O_NONBLOCK prevents waiting for a writer if a path resolves to a FIFO.
    # Avoid a filesystem-sized default buffer per session on Lustre. Standard
    # scalar NPY headers fit in 128 bytes. Large probe reads bypass this buffer.
    with open(path, "rb", buffering=128, opener=_nonblocking) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError(f"training input missing or empty: {path}")
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, actual = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            # Version 3 differs only in the encoding of field names. These are
            # plain numeric arrays with ASCII dtype descriptors, never records.
            shape, fortran, actual = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"{path}: unsupported NPY version {version}")
        if actual != np.dtype(dtype) or not shape or min(shape) <= 0:
            raise ValueError(f"{path}: wrong dtype or empty shape {actual}, {shape}")
        offset = stream.tell()
        size = math.prod(shape) * actual.itemsize
        if offset + size != info.st_size:
            raise ValueError(f"{path}: NPY length differs from header")
        header = {"name": path.name, "version": list(version), "dtype": actual.str, "shape": list(shape),
                  "fortran": fortran, "offset": offset, "bytes": info.st_size}
        probe = _probe(stream, offset, size) if sample else None
    if sample:
        probe.update(header, elapsed_s=time.monotonic() - start)
    return header, probe


def _nonblocking(path, flags):
    return os.open(path, flags | os.O_NONBLOCK)


def _inspect(index, row, pose_root, sample):
    folder = index.path_of(row)  # training priority, including subject-level CapgMyo
    with open(folder / "metadata.json", "rb", opener=_nonblocking) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"{folder}: metadata.json must be a regular file")
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != row["sidecar_sha256"]:
        raise ValueError(f"{folder}: metadata.json differs from manifest")
    meta = json.loads(raw)
    emg, probe = _array(folder / "data_int16.npy", np.int16, sample)
    headers, probes = [emg], [probe]
    shape = emg["shape"]
    # scripts/build_manifest.py: n_samples is trials * time in the 3-D case.
    if (len(shape) not in (2, 3) or shape[-1] != row["n_channels"]
            or math.prod(shape[:-1]) != row["n_samples"]
            or (len(shape) == 3 and shape[0] != row["n_segments"])
            or ("shape" in meta and shape != meta["shape"])):
        raise ValueError(f"{folder}: EMG shape differs from manifest or metadata")
    if PT.PoseStore.applies(row):
        if len(shape) != 2 or float(meta["native_fs_hz"]) != PT.NATIVE_FS_HZ:
            raise ValueError(f"{folder}: pose requires continuous native-rate EMG")
        target = PT.pose_dir(pose_root, folder)
        n = shape[0] // PT.BLOCK  # ingest discards the last incomplete block
        for name, dtype, expected in ((PT.POSE_FILE, np.float16, (n, PT.N_JOINTS)),
                                      (PT.VALID_FILE, np.bool_, (n,))):
            header, probe = _array(target / name, dtype, sample)
            if tuple(header["shape"]) != expected:
                raise ValueError(f"{target / name}: expected shape {expected}")
            headers.append(header)
            probes.append(probe)
    return folder, headers, probes


def check_inputs(arm, end, *, finish=False):
    """Same pins, eligibility and roots as contrastive_extension_jobs.check_inputs."""
    if finish is True:
        if (type(end) is not int or type(arm) is not str
                or (arm, end) not in (("CN", 39237), ("CR", 39237),
                                     ("C0", 49046), ("CN", 49046), ("CR", 49046))):
            raise ValueError("not a remaining contrastive segment")
    elif finish is not False or arm != "C0" or type(end) is not int or end != 39237:
        raise ValueError("input recovery only for C0-39237")
    if not os.environ.get("SLURM_JOB_ID", "").isdigit():
        raise ValueError("compute allocation required for input recovery")
    from wearusfm.training.run import load_index

    started = time.monotonic()
    cfg = jobs.recipe(arm, end)
    history = jobs.read(jobs.old.HISTORICAL / f"benchmark_{arm}.job.json")
    inputs = history["inputs"]
    pose_root = Path(cfg["loader"]["pose_root"])
    if (set(inputs) != {"manifest", "window_seconds", "pose_stats", "scales"}
            or Path(inputs["pose_stats"]["path"]) != pose_root / PT.STATS_FILE):
        raise ValueError("unexpected frozen input set or pose root")
    for item in inputs.values():
        if jobs.identity(Path(item["path"]))["sha256"] != item["sha256"]:
            raise ValueError(f"input file differs: {item['path']}")
    roots = [Path(p) for p in history["roots"]]
    index = load_index(Path(inputs["manifest"]["path"]), roots, cfg["datasets"], cfg["nested"])
    rows = [r for r, w in zip(index.rows, index.weights, strict=True) if w > 0]
    selected = _sample(rows)
    poses = sum(PT.PoseStore.applies(r) for r in rows)
    if not poses:
        raise ValueError("no eligible pose sessions")

    def inspect(row):
        key = _key(row)
        try:
            folder, headers, probes = _inspect(index, row, pose_root, key in selected)
        except (OSError, EOFError, ValueError, KeyError) as exc:
            raise ValueError(f"{row['dataset']} session {key}: {exc}") from exc
        record = [key, str(folder), row["sidecar_sha256"], headers]
        return _digest(record), probes if key in selected else None

    scan_start = time.monotonic()
    inventory = hashlib.sha256()
    samples = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for row, (digest, probes) in zip(rows, pool.map(inspect, rows), strict=True):
            inventory.update(bytes.fromhex(digest))
            if probes:
                samples.append({"dataset": row["dataset"], "session_sha256": _key(row), "arrays": probes})
    return {"sessions": len(rows), "pose_sessions": poses, "arrays": len(rows) + 2 * poses,
            "sessions_by_dataset": dict(Counter(r["dataset"] for r in rows)),
            "inputs_sha256": {k: v["sha256"] for k, v in inputs.items()},
            "metadata_and_header_inventory_sha256": inventory.hexdigest(),
            "sampling": {"method": "lowest_session_sha256_per_dataset", "limit": PER_DATASET,
                         "chunk_bytes": CHUNK, "sessions": samples},
            "workers": WORKERS, "scan_s": time.monotonic() - scan_start,
            "elapsed_s": time.monotonic() - started}
