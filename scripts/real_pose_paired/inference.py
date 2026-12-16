"""Frozen TEMPONet benchmark and paired EMG inference. Run with PYTHONPATH=src:scripts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib
import json
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time

import numpy as np
import torch


NATIVE_SHA = "0c19c4bc32a96e3b72d15a09770d204a747fa13b"
NATIVE_BLOBS = {
    "scripts/temponet_db8.py": "a99ba21309745cfca661280c4a41f4a7e378848d",
    "scripts/temponet_emg2pose.py": "ba8f17db8a7922afa4db6ca4d5f16caeadfcdea8",
    "src/wearusfm/harness/db8_regression.py": "60e4a86e11a22302d8c6a8b8b18b29f8a78c0590",
    "src/wearusfm/harness/emg2pose_regression.py": "e8bc4ef100d0975788a8ef51418f9d775031e685",
    "src/wearusfm/model/temponet.py": "7dfdf7a354097851d34e7d833e3a2dc8b5b6e8cc",
    "src/wearusfm/ingest/emg2pose.py": "d6d9a5fb45a9daeca3d6eabe65c087ce1c64bffe",
}
TRAIN_SHA = "b0ea9fb3ca8dfe52e7423f28fd97d8311e269624faff2ae434532b73a7735f1e"
EVAL_SHA = "39c895b73b9af2eb113e8942d58eabf028092f821a519bde0ee4f8a97a1c0622"
CHECKPOINT_SHA = "d2d4bed9887ad3e3eb7441ef442fc8b680f3841691d354414304b7764dac3582"
STATS_SHA = "757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e"
HISTORICAL = Path("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/temponet_emg2pose")
BATCH = 512
PER_USER = 4
N_WINDOWS = 18548
GPU_SECONDS = 7200
RESERVE_SECONDS = 300
MEMORY_BYTES = 32 * 2**30


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_json(path, expected):
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Changed JSON: {path}")
    return json.loads(data)


def load_native(root):
    root = Path(root).resolve()
    for rel, expected in NATIVE_BLOBS.items():
        data = (root / rel).read_bytes()
        require(
            hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == expected,
            f"Native source differs from {NATIVE_SHA}: {rel}",
        )
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    for rel in NATIVE_BLOBS:
        name = rel.split("/", 1)[1][:-3].replace("/", ".")
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == root / rel, f"Wrong imported {name}: {module.__file__}")
    return sys.modules["temponet_emg2pose"]


def signed_history(args):
    train = checked_json(args.train_run, TRAIN_SHA)
    evaluation = checked_json(args.eval_run, EVAL_SHA)
    require(
        train["code_sha"] == evaluation["code_sha"] == NATIVE_SHA
        and train["status"] == evaluation["train_status"] == "ok"
        and train["scale_exponent_k"] == evaluation["k"] == 0
        and train["args"]["epochs"] == 19
        and train["args"]["seed"] == 0
        and train["args"]["cudnn_mode"] == evaluation["args"]["cudnn_mode"] == "benchmark",
        "Training/evaluation contract differs",
    )
    alpha = np.asarray(evaluation["alpha"], dtype=np.float32)
    require(alpha.shape == (20,) and np.all((0 <= alpha) & (alpha < 1)), "Wrong alpha")
    return train, alpha


def build_model(native, checkpoint, pose_root, device, *, reference):
    mu, sd = native.R.pose_stats_all(pose_root)
    mu, sd = [torch.as_tensor(a, device=device, dtype=torch.float32) for a in (mu, sd)]
    if reference:
        net, _, _ = native.build(0, device, 1e-4)
    else:
        from wearusfm.model.temponet import TEMPONet

        net = TEMPONet(in_channels=16, window=256, out_dim=20, causal=False, dropout=0.5).to(device)
    require(sum(p.numel() for p in net.parameters()) == 71412, "TEMPONet parameter count")
    model = native.T.denormalizer(net, mu, sd)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    require(torch.equal(model.mu, mu) and torch.equal(model.sd, sd), "Checkpoint train statistics differ")
    return model.eval()


def sample_indices(rows):
    by_user = defaultdict(list)
    for i, row in enumerate(rows):
        key = f"realpose-v1|window|{row['user']}|{row['stem']}|{row['start']}"
        by_user[row["user"]].append((hashlib.sha256(key.encode()).hexdigest(), key, i))
    users = sorted(by_user, key=lambda u: hashlib.sha256(f"realpose-v1|user|{u}".encode()).digest())
    require(len(users) == 15 and min(map(len, by_user.values())) >= PER_USER, "Insufficient benchmark rows")
    return [i for user in users for _, _, i in sorted(by_user[user])[:PER_USER]]


def ema_window(raw, alpha):
    """Replicate the historical FP32 recurrence, including unlabeled warmup blocks."""
    out = np.empty_like(raw)
    out[0] = raw[0]
    complement = np.float32(1) - alpha
    for k in range(1, len(raw)):
        out[k] = alpha * out[k - 1] + complement * raw[k]
    return out


@torch.inference_mode()
def predict_window(model, signal, start, ends, scale, device, batch=BATCH):
    require(
        len(ends)
        and ends[0] - 255 >= start
        and ends[-1] < start + 8000
        and start + 8000 <= len(signal)
        and np.all(np.diff(ends) == 10)
        and np.all(ends % 10 == 9),
        f"Endpoint outside its window or off grid at {start}",
    )
    require(
        signal.shape[1:] == (16,) and signal.dtype == np.int16 and np.isfinite(scale) and scale > 0,
        "Invalid input channels/dtype/scale",
    )
    # Copy only this four-second window to device. All indexing below is local to this recording.
    emg = torch.from_numpy(np.array(signal[start : start + 8000], copy=True)).to(device)
    history = torch.arange(-255, 1, device=device)
    local = torch.from_numpy(ends - start).to(device)
    factor = torch.tensor(1.0 / scale, dtype=torch.float32, device=device)
    raw = np.empty((len(ends), 20), dtype=np.float32)
    for offset in range(0, len(ends), batch):
        selected = local[offset : offset + batch, None] + history
        x = emg[selected].permute(0, 2, 1).contiguous().float() * factor
        result = model(x)
        require(result.dtype == torch.float32 and result.shape == (len(x), 20), "Invalid forward output")
        raw[offset : offset + len(x)] = result.cpu().numpy()
    require(np.isfinite(raw).all(), f"Nonfinite endpoint in window at {start}")
    return raw


def reference_blocks(start):
    # Keys derived from the textual window start and physical grid, independently of adapter geometry.
    return [(start + 255) // 10, (start + 4000) // 10, (start + 7699 - 5) // 10]


def keyed_parity(native, model, records, csv, emg_root, observations, device):
    """Only keys cross to the original path. Original CSV order, offsets, factors and ends stay independent."""
    from real_pose_paired.geometry import verify_files

    keys = {(user, stem) for user, stem, _ in observations}
    csv_rows = sorted(
        (r for r in native.R.read_rows(csv) if r["split"] == "val" and (r["user"], Path(r["filename"]).stem) in keys),
        key=lambda r: r["filename"],
    )
    lookup = {(r["user"], Path(r["filename"]).stem): i for i, r in enumerate(csv_rows)}
    require(len(csv_rows) == len(keys) == len(lookup), "Ambiguous/missing native CSV key")
    # Records were content verified immediately before the production pass. Check their immutable
    # stat signature across the original HostStore read as well.
    for key in keys:
        verify_files(records[key], content=False)
    store = native.HostStore(csv_rows, emg_root, k=0)
    ends, factors, expected = [], [], []
    for (user, stem, j), value in observations.items():
        i = lookup[user, stem]
        e = int(native.R.block_end(j))
        require(255 <= e < store.n[i], f"Native endpoint out of range: {(user, stem, j)}")
        ends.append(int(store.offset[i]) + e)
        factors.append(store.factor[i])
        expected.append(value)
    ref = native.predict(model, store, torch.tensor(ends), torch.stack(factors), device)
    for key in keys:
        verify_files(records[key], content=False)
    expected = np.asarray(expected)
    close = np.isclose(expected, ref, rtol=1e-5, atol=1e-4)
    if not close.all():
        row, joint = np.argwhere(~close)[0]
        key = list(observations)[row]
        raise ValueError(
            f"Native keyed mismatch at {key}, joint {joint}: adapter={expected[row,joint]}, native={ref[row,joint]}"
        )
    return {
        "passed": True,
        "keys": [list(key) for key in observations],
        "max_abs_rad": float(np.abs(expected - ref).max()),
        "atol_rad": 1e-4,
        "rtol": 1e-5,
    }


def context(device):
    props = torch.cuda.get_device_properties(device)
    return {
        "gpu": props.name,
        "vram_bytes": props.total_memory,
        "compute_capability": [props.major, props.minor],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "benchmark": torch.backends.cudnn.benchmark,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "threads": torch.get_num_threads(),
        "batch": BATCH,
    }


def benchmark_gate(timing, n_records, n_selected, n_endpoints, full_endpoints, fixed_s, vram_total):
    projection = {
        "fixed_setup_s": fixed_s,
        "source_io_s": timing["source_io_s"] * n_records / timing["records"],
        "endpoint_s": timing["endpoint_s"] * full_endpoints / n_endpoints,
        "output_s": timing["output_s"] * N_WINDOWS / n_selected,
    }
    wall = 1.5 * sum(projection.values())
    # Full-map pages can stay resident even after flush, so include both complete output maps in RSS.
    rss = timing["rss_bytes"] + 2 * N_WINDOWS * 148 * 20 * 8
    passed = (
        wall <= GPU_SECONDS - RESERVE_SECONDS
        and rss <= 0.8 * MEMORY_BYTES
        and timing["vram_reserved_bytes"] <= 0.8 * vram_total
    )
    return {
        "passed": passed,
        "projected_components_s": projection,
        "time_margin": 1.5,
        "projected_full_s": wall,
        "wall_budget_s": GPU_SECONDS,
        "slurm_reserve_s": RESERVE_SECONDS,
        "rss_bound_bytes": rss,
        "rss_cap_bytes": int(0.8 * MEMORY_BYTES),
        "vram_cap_bytes": int(0.8 * vram_total),
    }


def run(args, workdir):
    from real_pose_paired import geometry as geo

    benchmark = args.stage == "benchmark"
    began = time.monotonic()
    directory = args.manifest_dir
    manifest_path = directory / "manifest.json"
    manifest_sha = digest(manifest_path)
    manifest = checked_json(manifest_path, manifest_sha)
    require(manifest["schema"] == "real_pose_paired.v1" and manifest["status"] == "passed", "CPU parity not passed")
    require(manifest["geometry_sha256"] == digest(geo.__file__), "CPU and GPU patch reduction implementations differ")
    rows, records = manifest["rows"], manifest["records"]
    require(len(rows) == N_WINDOWS and len(records) == 1950, "Wrong panel size")
    indices = sample_indices(rows) if benchmark else list(range(len(rows)))
    selected = defaultdict(list)
    for dest, idx in enumerate(indices):
        row = rows[idx]
        rec = records[row["recording"]]
        require((rec["user"], rec["stem"]) == (row["user"], row["stem"]), f"Wrong recording for cache row {idx}")
        selected[row["recording"]].append((idx, dest))
    blocks, support = (
        np.load(geo.verified_artifact(directory, manifest, name), mmap_mode="r", allow_pickle=False)
        for name in ("blocks.npy", "support.npy")
    )
    require(
        blocks.shape == support.shape == (len(rows), 148) and blocks.dtype == np.uint8 and support.dtype == bool,
        "Wrong manifest support arrays",
    )
    inputs = manifest["inputs"]
    for name in ("temponet_checkpoint", "pose_stats", "csv"):
        geo.check_pin(inputs[name], content=True)
    ckpt = Path(inputs["temponet_checkpoint"]["path"])
    require(
        inputs["temponet_checkpoint"]["sha256"] == CHECKPOINT_SHA
        and ckpt.stat().st_size == 313772
        and inputs["pose_stats"]["sha256"] == STATS_SHA,
        "Model/statistics pin differs from protocol",
    )
    pose_root = Path(manifest["pose_root"])
    require(
        (pose_root / "pose_stats.json").resolve() == Path(inputs["pose_stats"]["path"]).resolve(), "Unbound pose stats"
    )
    train, alpha = signed_history(args)
    native = load_native(args.native_root or train["code_dir"])
    native.setup_torch("benchmark")
    require(torch.cuda.is_available(), "GPU stage requires CUDA")
    device = torch.device("cuda")
    runtime = context(device)
    identity = {
        "schema": "real_pose_paired.inference.v1",
        "manifest_sha256": manifest_sha,
        "adapter_sha256": digest(__file__),
        "geometry_sha256": digest(geo.__file__),
        "runtime": runtime,
        "native_commit": NATIVE_SHA,
        "native_blobs": NATIVE_BLOBS,
        "train_sha256": TRAIN_SHA,
        "eval_sha256": EVAL_SHA,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "stats_sha256": STATS_SHA,
    }
    # All real windows start on a multiple of 400, hence have the same batch geometry. Recompute
    # the geometry over the entire manifest without allocating another array of endpoint indices.
    full_shapes = {(row["start"] % 10, row["n_patches"]) for row in rows}
    require(full_shapes == {(0, 160)}, f"Unexpected full panel geometry: {full_shapes}")
    ends0, _ = geo.window_geometry(0, 8000)
    shapes = sorted({len(ends0[i : i + BATCH]) for i in range(0, len(ends0), BATCH)})
    require(BATCH in shapes, "Missing complete batch")
    n_records = len({r["recording"] for r in rows})
    require(n_records == 1923, "Wrong number of recordings with windows")
    full_endpoints = len(rows) * len(ends0)
    bench_sha = None
    if not benchmark:
        bench_sha = digest(args.benchmark)
        gate = checked_json(args.benchmark, bench_sha)
        require(all(gate[k] == v for k, v in identity.items()), "Benchmark and production identities differ")
        require(
            gate["stage"] == "benchmark"
            and gate["status"] == "passed"
            and gate["gate"]["passed"]
            and gate["native_parity"]["passed"]
            and gate["indices"] == sample_indices(rows)
            and gate["batch_shapes"] == shapes
            and gate["total_full_endpoints"] == full_endpoints,
            "Production benchmark gate not satisfied",
        )
    model = build_model(native, ckpt, pose_root, device, reference=False)
    # cuDNN algorithm search for the full batch and tail is charged once under fixed startup.
    with torch.inference_mode():
        for size in shapes:
            probe = model(torch.zeros(size, 16, 256, device=device))
            require(torch.isfinite(probe).all().item(), "Nonfinite warmup")
            del probe
    torch.cuda.synchronize()
    output_payload_bytes = 2 * len(indices) * 148 * 20 * np.dtype(np.float64).itemsize
    require(
        shutil.disk_usage(workdir).free >= output_payload_bytes + 4096, "Insufficient filesystem space for predictions"
    )
    fixed_s = time.monotonic() - began
    timings = {"source_io_s": 0.0, "endpoint_s": 0.0, "output_s": 0.0, "records": len(selected)}
    begin_output = time.monotonic()
    files = ("raw_rad.npy", "ema_rad.npy")
    outputs = [
        np.lib.format.open_memmap(workdir / name, mode="w+", dtype=np.float64, shape=(len(indices), 148, 20))
        for name in files
    ]
    timings["output_s"] += time.monotonic() - begin_output
    observations = {}
    endpoint_count = 0
    for rid, group in selected.items():
        rec = records[rid]
        t = time.monotonic()
        geo.verify_files(rec)
        emg = np.load(rec["files"]["data_int16.npy"]["path"], mmap_mode="r", allow_pickle=False)
        require(emg.shape == (rec["n_samples"], 16), f"Changed recording shape: {rec['stem']}")
        timings["source_io_s"] += time.monotonic() - t
        for idx, dest in group:
            row = rows[idx]
            t = time.monotonic()
            start = row["start"]
            try:
                ends, patch = geo.window_geometry(start, rec["n_samples"])
                raw = predict_window(model, emg, start, ends, rec["int16_scale"], device)
                valid = geo.endpoint_valid(ends, patch, blocks[idx])
                values = [geo.reduce_patches(pred, patch, valid) for pred in (raw, ema_window(raw, alpha))]
                for v in values:
                    require(
                        np.array_equal(np.isfinite(v), np.broadcast_to(support[idx, :, None], v.shape)),
                        "Predicted support differs from frozen support",
                    )
            except (ValueError, FloatingPointError) as err:
                raise ValueError(f"Window ({row['user']}, {row['stem']}, {start}): {err}") from err
            endpoint_count += len(ends)
            timings["endpoint_s"] += time.monotonic() - t
            t = time.monotonic()
            for pred_out, v in zip(outputs, values):
                pred_out[dest] = v
            timings["output_s"] += time.monotonic() - t
            if benchmark:
                for j in reference_blocks(start):
                    # No candidate end/factor or tensor is passed to the reference.
                    k = np.flatnonzero(ends == j * 10 + 9)
                    require(len(k) == 1, f"Missing candidate endpoint: {(idx,j)}")
                    key = (row["user"], row["stem"], j)
                    require(key not in observations, f"Overlapping parity sample: {key}")
                    observations[key] = raw[k.item()].copy()
        t = time.monotonic()
        del emg
        geo.verify_files(rec, content=False)
        timings["source_io_s"] += time.monotonic() - t
    require(endpoint_count == len(indices) * len(ends0), "Incomplete endpoint coverage")
    t = time.monotonic()
    for pred_out in outputs:
        pred_out.flush()
    artifacts = {name: {"sha256": digest(workdir / name), "bytes": (workdir / name).stat().st_size} for name in files}
    timings["output_s"] += time.monotonic() - t
    native_parity = None
    if benchmark:
        reference = build_model(native, ckpt, pose_root, device, reference=True)
        records_by_key = {(r["user"], r["stem"]): r for r in records}
        native_parity = keyed_parity(
            native, reference, records_by_key, inputs["csv"]["path"], manifest["emg_root"], observations, device
        )
        # Benchmark output files contained only the fixed sample. Keep measurements/identities and
        # parity, dispose of temporary numeric outputs before publication (no scores in this stage).
        for name in files:
            (workdir / name).unlink()
    for name in ("temponet_checkpoint", "pose_stats", "csv"):
        geo.check_pin(inputs[name], content=False)
    require(digest(manifest_path) == manifest_sha, "Preflight receipt replaced during run")
    for name in ("blocks.npy", "support.npy"):
        geo.verified_artifact(directory, manifest, name)
    timings["vram_reserved_bytes"] = torch.cuda.max_memory_reserved()
    timings["vram_allocated_bytes"] = torch.cuda.max_memory_allocated()
    timings["rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1024 if sys.platform.startswith("linux") else 1
    )
    timings["fixed_s"] = fixed_s
    timings["elapsed_s"] = time.monotonic() - began
    timings["microseconds_per_endpoint"] = timings["endpoint_s"] * 1e6 / endpoint_count
    receipt = {
        **identity,
        "stage": args.stage,
        "status": "passed",
        "units": "radians",
        "batch_shapes": shapes,
        "dtype": "float64",
        "axes": ["cache_window", "patch_6_to_153", "ingest_joint"],
        "timing": timings,
        "n_rows": len(indices),
        "sample_output_bytes": sum(a["bytes"] for a in artifacts.values()),
        "full_prediction_payload_bytes": 2 * N_WINDOWS * 148 * 20 * 8,
        "endpoint_count": endpoint_count,
        "total_full_endpoints": full_endpoints,
    }
    if benchmark:
        receipt.update(
            indices=indices,
            native_parity=native_parity,
            gate=benchmark_gate(
                timings, n_records, len(indices), endpoint_count, full_endpoints, fixed_s, runtime["vram_bytes"]
            ),
        )
        if not receipt["gate"]["passed"]:
            receipt["status"] = "resource_gate_failed"
    else:
        receipt.update(artifacts=artifacts, benchmark_sha256=bench_sha)
    name = "benchmark.json" if benchmark else "inference.json"
    (workdir / name).write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return receipt["status"] == "passed"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["benchmark", "infer"])
    p.add_argument("--manifest-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--benchmark", type=Path, help="Passed benchmark.json, required for infer")
    p.add_argument("--native-root", type=Path, help="Frozen native checkout (defaults to historical run.code_dir)")
    p.add_argument("--train-run", type=Path, default=HISTORICAL / "train_20261111/run.json")
    p.add_argument("--eval-run", type=Path, default=HISTORICAL / "eval_20261111/eval.json")
    args = p.parse_args(argv)
    require(bool(args.benchmark) == (args.stage == "infer"), "Provide benchmark receipt for infer only")
    require(not args.out.exists(), f"Output directory already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=args.out.parent, prefix=f".{args.out.name}."))
    try:
        passed = run(args, scratch)
        scratch.rename(args.out)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
