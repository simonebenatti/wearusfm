"""CPU-only reconstruction, provenance and parity for the frozen emg2pose val panel."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

import tokenizer_pose_readout as historical
from wearusfm.data import pose_targets as PT, pretraining_loader as loader
from wearusfm.harness.pose_eval import SEED_WINDOWS, fixed_windows
from wearusfm.ingest.emg2pose import _SAFE_RE
from wearusfm.ingest.emg2pose_pose import JOINTS, ZERO_ATOL

from . import geometry as G

ROOT = Path(__file__).resolve().parents[2]
INFRA = ROOT / "results/infra"
EXTRACT = INFRA / "consolidation_long_20261105/execution/receipts/LONG-G49046-pose-val-20261105.json"
PLAN = INFRA / "pose_temponet_execution_20261121_A1/plan_controls.json"
HEADER = INFRA / "pose_temponet_execution_20261120/real_input_headers/headers.json"
CSV_PROVENANCE = INFRA / "pilot_posa/b_e1e2_20261028/final/extract_provenance.json"
MAE_REFERENCE = Path(__file__).with_name("expected_fm_mae.json")
MODEL = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/temponet_emg2pose/train_20261111/model_final.pt"
MODEL_SHA = "d2d4bed9887ad3e3eb7441ef442fc8b680f3841691d354414304b7764dac3582"
FIELDS = ("user", "stem", "session", "stage", "side")
N = 18548
require = G.require


def read_json(path):
    return json.loads(Path(path).read_text())


def input_pins(receipt):
    inputs = read_json(PLAN)["inputs"]
    selected = {k: inputs[k] for k in ("cache_val", "pose_stats", "post_ridge_predictions", "trained_head_predictions")}
    csv_info = read_json(CSV_PROVENANCE)
    guard = receipt["checkpoint_guard"]
    require(receipt["complete"] and receipt["which"] == "teacher" and receipt["checkpoint_step"] == 49046
            and guard["restored_state_verified"] and guard["config"]["loader"]["pose_unprompted"]
            and receipt["raw_inputs"]["unchanged"], "historical extraction receipt differs")
    selected.update(csv={"path": csv_info["csv"], "sha256": csv_info["csv_sha256"]},
                    temponet_checkpoint={"path": MODEL, "bytes": 313772, "sha256": MODEL_SHA},
                    teacher_checkpoint={"path": guard["checkpoint"], "bytes": 454381728, "sha256": guard["checkpoint_sha256"]})
    return {k: G.file_pin(v["path"], v) for k, v in selected.items()}


def validation_rows(path):
    with open(path, newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    rows = [r for r in all_rows if r["split"] == "val"]
    other = {r["user"] for r in all_rows if r["split"] != "val"}
    require(not any(r["user"] in other for r in rows), "validation subject shared with another split")
    require(len({Path(r["filename"]).stem for r in rows}) == len(rows), "ambiguous CSV recording")
    return sorted(rows, key=lambda r: (r["user"], r["session"], Path(r["filename"]).stem))


def load_cache(pins, receipt):
    path = pins["cache_val"]["path"]
    data = historical.read_targets(path)
    require(data["target"].shape == (N, 160, 20) and np.all(data["lengths"] == 160)
            and data["n_recordings"] == 1950, "panel geometry differs")
    require(historical.target_signature(data) == receipt["details"]["targets"], "archived support, target or order differs")
    with np.load(path, allow_pickle=False) as z:
        require(bool(z["has_head"]) and int(z["dim"]) == 384 and json.loads(str(z["config_json"])) ==
                read_json(HEADER)["cache_val"]["config"], "unexpected teacher configuration")
        valid = z["key_time_valid"]
        require(valid.dtype == bool and valid.shape == (N, 160) and valid.all()
                and historical.arrays_hash(valid) == receipt["details"]["key_time_valid_sha256"], "time support differs")
        native = z["pred"]
    with np.load(pins["trained_head_predictions"]["path"], allow_pickle=False) as z:
        fm = z["prediction"]
    require(native.dtype == np.float32 and fm.dtype == np.float64 and fm.shape == (N, 148, 20)
            and np.array_equal(fm, native[:, 6:154]), "archived PoseHead predictions differ at native crop")
    require(np.array_equal(data["central_mask"], np.broadcast_to(data["central_mask"][:, :, :1], fm.shape)),
            "joint masks differ on canonical panel")
    return data, fm


def record_files(emg_dir, pose_dir, historical_states):
    paths = [emg_dir / "metadata.json", emg_dir / "data_int16.npy",
             pose_dir / PT.META_FILE, pose_dir / PT.POSE_FILE, pose_dir / PT.VALID_FILE]
    result = {}
    for path in paths:
        require(str(path) in historical_states, f"source not in historical extraction: {path}")
        previous = historical_states[str(path)]
        # Refresh changed timestamps. The historical ledger has no content digests.
        result[path.name] = G.file_pin(path, {key: previous[key] for key in ("bytes", "inode")})
    return result


def inspect_record(csv_row, emg_root, store, states, cfg):
    user, stem = csv_row["user"], Path(csv_row["filename"]).stem
    relative = Path("u" + _SAFE_RE.sub("_", user)) / _SAFE_RE.sub("_", stem)
    emg_dir, pose_dir = emg_root / relative, store.root / relative
    files = record_files(emg_dir, pose_dir, states)
    view = loader.SessionView.open(emg_dir, cfg.split_at_gaps, files["metadata.json"]["sha256"])
    pose = read_json(pose_dir / PT.META_FILE)
    blocks, valid = store.entry(view)
    require(view.meta["csv_row"] == csv_row == pose["csv_row"] and pose["source_member"] == view.meta["source_member"]
            and Path(pose["source_member"]).stem == stem and pose["user"] == user and pose["stem"] == stem
            and all(pose[k] == csv_row[k] for k in ("side", "split", "moving_hand")), f"sidecar identity: {relative}")
    montage = view.montage
    channels = [c["sensor_coords"]["channel_index"] for group in montage["groups"] for c in group["channels"]]
    require(montage["dataset_name"] == "emg2pose" and montage["session_id"] == stem
            and montage["subject_id"] == "emg2pose_" + relative.parent.name
            and channels == list(range(16)), f"EMG montage/column order: {relative}")
    n = len(view.arr)
    require(view.arr.dtype == np.int16 and view.arr.shape == (n, 16) and view.meta["shape"] == [n, 16]
            and view.fs == pose["native_fs_hz"] == 2000 and n == pose["n_samples"]
            and np.ndim(view.scale) == 0 and np.isfinite(view.scale) and view.scale > 0
            and view.scale == view.meta["int16_scale"], f"EMG geometry or scale: {relative}")
    require(blocks.shape == (n // 10, 20) and blocks.dtype == np.float16 and valid.dtype == bool
            and pose["n_blocks"] == len(blocks) and pose["n_valid_blocks"] == int(valid.sum())
            and pose["joints"] == list(JOINTS) and pose["block_samples"] == 10 and pose["pose_fs_hz"] == 200
            and pose["zero_margin_samples"] == 280 and pose["zero_atol"] == ZERO_ATOL, f"pose grid/ingest: {relative}")
    rec = {k: csv_row[k] for k in ("user", "session", "stage", "side", "moving_hand")}
    rec.update(stem=stem, relative_dir=str(relative), emg_dir=str(emg_dir), pose_dir=str(pose_dir),
               int16_scale=float(view.scale), n_samples=n, files=files,
               spans=[[s, e] for _, s, e, _ in view.spans])
    return rec, view, blocks, valid


def verify_oracle(start, n, blocks, valid, mean, std, target, mask):
    """Run the same manifested block selection and patch averaging used on network outputs."""
    ends, patch = G.window_geometry(start, n)
    packed = G.pack_blocks(ends, patch, valid)
    selected = G.endpoint_valid(ends, patch, packed)
    require(np.all((ends - 9) % 10 == 0) and np.all(ends - 255 >= start) and np.all(ends < start + 8000),
            "oracle endpoint outside within-window history")
    j = (ends - 9) // 10
    require(valid[j[selected]].all(), "invalid pose block selected by adapter")
    physical = G.reduce_patches(blocks[j], patch, selected)
    require(np.array_equal(np.isfinite(physical), mask), "oracle patch support differs")
    normalized = ((physical - mean) / std).astype(np.float32)
    require(np.array_equal(normalized[mask], target[mask]), "oracle patch target differs")
    return packed


def build_panel(data, csv_rows, emg_root, store, receipt):
    cfg = loader.signed_config()
    rows = data["meta"]
    indexed = defaultdict(list)
    for i, row in enumerate(rows):
        indexed[row["recording"]].append(i)
    keys = [(r["user"], r["stem"], r["start"]) for r in rows]
    require(len(set(keys)) == len(keys) and len(indexed) == 1923 and
            len(csv_rows) == 1950 and all(0 <= i < len(csv_rows) for i in indexed), "recording key/count mismatch")
    states = receipt["raw_inputs"]["file_states"]
    require(len(states) == 9750, "incomplete historical source inventory")
    records, used_paths = [], set()
    bitsets = np.empty((len(rows), 148), dtype=np.uint8)
    for ri, csv_row in enumerate(csv_rows):
        rec, view, blocks, valid = inspect_record(csv_row, emg_root, store, states, cfg)
        rec_rows = indexed.get(ri, [])
        wins = fixed_windows(view, cfg, 10, 4., SEED_WINDOWS)
        if wins and not rec_rows:
            # The extractor also skipped a session when a robust EMG scale was unavailable.
            try:
                loader.estimate_session_scale(view, cfg, np.random.default_rng([SEED_WINDOWS, ri]))
            except ValueError:
                wins = []
        require(len(wins) == len(rec_rows), f"{rec['stem']}: different number of historical windows")
        for idx, win in zip(rec_rows, wins):
            row = rows[idx]
            key = keys[idx]
            require(all(row[k] == rec[k] for k in FIELDS) and row["fs"] == view.fs and win.n_patches == row["n_patches"]
                    and win.start == row["start"] and win.start % 400 == 0 and win.stop - win.start == 8000
                    and win.span[0] <= win.start and win.stop <= win.span[1], f"{key}: window key/grid/span differs")
            t, m, sd = store.window({"dataset": "emg2pose"}, view, win, cfg.patch_ms)
            require(np.array_equal(m, data["mask"][idx]) and np.array_equal(t[m], data["target"][idx][m])
                    and np.array_equal(sd, data["std"][idx]), f"{key}: historical PoseStore parity failed")
            try:
                bitsets[idx] = verify_oracle(win.start, len(view.arr), blocks, valid, store.mean_all, sd,
                                            data["target"][idx, 6:154], data["central_mask"][idx])
            except ValueError as exc:
                raise ValueError(f"{key}: {exc}") from exc
        G.verify_files(rec, content=False)
        records.append(rec)
        used_paths.update(v["path"] for v in rec["files"].values())
    require(used_paths == set(states), "historical and current source lists differ")
    return records, bitsets


def metric_parity(data, fm, pins):
    with np.load(pins["post_ridge_predictions"]["path"], allow_pickle=False) as z:
        ridge = z["prediction"]
    require(ridge.dtype == np.float64 and ridge.shape == fm.shape, "wrong ridge shape")
    result = {}
    for name, prediction, expected in (("fm", fm, 0.7786289843513977), ("ridge", ridge, 0.7859020004638595)):
        summary = historical.summarize(data, prediction)["groups"]
        dyn = summary["dynamic"]["centered"]
        edyn = dyn["centered_mse_ratio"]
        require(abs(edyn - expected) <= 1e-12 and summary["dynamic"]["n_selected_windows"] == 8329
                and (dyn["n_windows"], dyn["n_window_joints"], dyn["n_valid_elements"], dyn["n_users"])
                == (8327, 166540, 20119920, 15), f"{name}: historical dynamics parity failed")
        result[name] = {"E_dyn": edyn, "selected": 8329, "supported": dyn["n_windows"],
                        "window_joints": dyn["n_window_joints"], "elements": dyn["n_valid_elements"],
                        "users": dyn["n_users"], "centered_target_ss": dyn["sums"]["vary"]}
        if name == "fm":
            group = summary["all"]
            actual, expected_users = group["mae_per_user"], read_json(MAE_REFERENCE)["mae_per_user"]
            require(actual.keys() == expected_users.keys() and abs(group["mae_rad"] - 0.24289918836129762) <= 1e-7
                    and sum(x["n_valid_elements"] for x in actual.values()) == 41195100, "FM pooled MAE parity failed")
            for u, row in actual.items():
                n = row["n_valid_elements"]
                require(n == expected_users[u]["n_valid_elements"] and
                        abs(row["error_sum_rad"] - expected_users[u]["error_sum_rad"]) / n <= 1e-7,
                        f"{u}: historical all-window MAE differs")
            result[name].update(pooled_mae_rad=group["mae_rad"], per_user=actual)
    require(result["fm"]["centered_target_ss"] == result["ridge"]["centered_target_ss"], "paired denominator differs")
    return result


def support_report(rows, bitsets, pose_var):
    users = np.array([row["user"] for row in rows])
    dynamic = np.isfinite(pose_var) & (pose_var >= historical.THRESHOLD)
    patches = (bitsets != 0).sum(axis=1)
    popcount = np.unpackbits(np.arange(32, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    valid_blocks = popcount[bitsets].sum(axis=1)
    result = {}
    for u in sorted(set(users)):
        result[u] = {}
        for group, pick in (("all", users == u), ("dynamic", (users == u) & dynamic)):
            n = int(pick.sum())
            result[u][group] = dict(selected=n, undefined_pose_var=int((pick & ~np.isfinite(pose_var)).sum()),
                                    blocks_before=n * 740, blocks_after=int(valid_blocks[pick].sum()),
                                    patches_before=n * 148, patches_after=int(patches[pick].sum()),
                                    elements_before=n * 148 * 20, elements_after=int(patches[pick].sum()) * 20,
                                    no_valid_patch=int((pick & (patches == 0)).sum()),
                                    one_valid_patch=int((pick & (patches == 1)).sum()),
                                    windows_for_centering=int((pick & (patches >= 2)).sum()))
    return result


def execute(out):
    from .analysis import select_traces

    started = perf_counter()
    out = Path(out).absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), f"occupied output: {out}")
    disk = shutil.disk_usage(out.parent)
    require(disk.free >= 800_000_000, f"insufficient free bytes in {out.parent}: {disk.free}")
    receipt = read_json(EXTRACT)
    pins = input_pins(receipt)
    store = PT.PoseStore(Path(pins["pose_stats"]["path"]).parent, cache=1, include_unprompted=True)
    require(not store.per_side and store.stats["split"] == "train" and store.stats["joints"] == list(JOINTS)
            and store.stats_sha256 == pins["pose_stats"]["sha256"], "expected common training statistics")
    emg_root = store.root.with_name("emg2pose")
    data, fm = load_cache(pins, receipt)
    records, bitsets = build_panel(data, validation_rows(pins["csv"]["path"]), emg_root, store, receipt)
    support = data["central_mask"][:, :, 0]
    require(np.array_equal(support, bitsets != 0), "manifest blocks do not reproduce the archived support")
    parity = metric_parity(data, fm, pins)
    traces = select_traces(data["meta"], np.isfinite(data["pose_var"]) & (data["pose_var"] >= historical.THRESHOLD),
                           support, joint_idx=JOINTS.index("INDEX_PIP_FE"))
    for pin in pins.values():
        G.check_pin(pin, content=False)
    for rec in records:
        G.verify_files(rec, content=False)
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".paired-preflight-") as work:
        staging = Path(work) / "preflight"
        staging.mkdir()
        arrays = dict(target=data["target"][:, 6:154], fm=fm, support=support, pose_var=data["pose_var"],
                      blocks=bitsets, mean=store.mean_all, std=store.std_all)
        for name, value in arrays.items():
            np.save(staging / (name + ".npy"), value, allow_pickle=False)
        (staging / "trace_selection.json").write_text(json.dumps(traces, indent=2, allow_nan=False) + "\n")
        artifacts = {}
        for artifact in sorted(staging.iterdir()):
            artifacts[artifact.name] = {"bytes": artifact.stat().st_size, "sha256": G.digest(artifact)}
        original_states = receipt["raw_inputs"]["file_states"]
        manifest = dict(schema="real_pose_paired.v1", status="passed", code_sha=code_sha,
                        geometry_sha256=G.digest(Path(G.__file__)), inputs=pins, emg_root=str(emg_root),
                        pose_root=str(store.root), support_counts=support_report(data["meta"], bitsets, data["pose_var"]),
                        rows=data["meta"], records=records, users=sorted(parity["fm"]["per_user"]), joints=list(JOINTS),
                        timing={"elapsed_s": perf_counter() - started}, artifacts=artifacts, traces=traces,
                        historical_parity=parity, output_filesystem_free_before_bytes=disk.free,
                        historical_extraction=dict(receipt=str(EXTRACT.relative_to(ROOT)), sha256=G.digest(EXTRACT),
                                                   targets=receipt["details"]["targets"], key_time_valid_sha256=receipt["details"]["key_time_valid_sha256"],
                                                   files=len(original_states), source_bytes=sum(p["bytes"] for p in original_states.values()),
                                                   historical_match=["bytes", "inode"], current_fingerprint="SHA-256"),
                        block_encoding="uint8, bit i = valid center of native block in crop patch, chronological i=0..4",
                        target_unit="standardized per joint", fm_unit="standardized per joint", pose_var_group_threshold=historical.THRESHOLD)
        (staging / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n")
        os.rename(staging, out)
    return out / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    manifest = execute(parser.parse_args().out)
    print(json.dumps({"manifest": str(manifest), "sha256": G.digest(manifest), "status": "passed"}))


if __name__ == "__main__":
    main()
