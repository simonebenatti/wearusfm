"""Verify the frozen offline val sequences and return masked angles in degrees.

Run from the root with python -m scripts.trajectory_pose.panel INPUTS --stats STATS.
INPUTS holds val.npz, raw_rad.npy, ema_rad.npy. No latents or signals are decoded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


EXEC = Path(__file__).resolve().parents[2] / "results/infra/real_pose_paired_20261216/execution"
# Independent anchors from the completed, paired run at 9d5fa4c0, merged in 66a7473f.
PINS = {
    "preflight/manifest.json": "ce59c9637a99b07e9e88464356bef76651e437418cbc7dec8481be157b67f204",
    "inference/inference.json": "8fc0ae374ba0f36dfa94cc475a0e98407aec3e70e1ef57bd0ee0c2aa3625758c",
    "prediction_arrays_WORK.json": "2e4d17ef0fa8423f3fe10a47a0156f8dfe07b96dcea0e31bbb9f890c017c41bb",
    "analysis/results.json": "d8ae36ab4da3e5eda682a652074257bf46c713d1ad6b64c71496f790788ce5f7",
    "analysis/accumulators.json": "28fe463727938c30147aaddd0dd3098e3345fc6fe5f96b7153ab3a2da2bd789b",
}
CROP = slice(6, 154)
N = 18548
MODELS = ("fm", "raw", "ema")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _verify(path, pin):
    size = path.stat().st_size
    _check(size == pin.get("bytes", size), f"{path.name} size")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    _check(digest.hexdigest() == pin["sha256"], f"{path.name} SHA256")
    return {"bytes": size, "sha256": digest.hexdigest()}


def _anchor(name):
    path = EXEC / name
    _verify(path, {"sha256": PINS[name]})
    return json.loads(path.read_bytes())


def _array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(json.dumps([array.dtype.str, array.shape]).encode())
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def _check_npy(value, pin, name, dtype=None):
    """Recreate the preflight np.save digest without writing or copying the whole crop."""
    dt = np.dtype(dtype or value.dtype)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": dt.str, "fortran_order": False, "shape": value.shape})
    digest = hashlib.sha256(header.getvalue())
    for i in range(0, len(value), 128):
        digest.update(memoryview(np.ascontiguousarray(value[i:i + 128], dtype=dt)).cast("B"))
    _check(header.tell() + value.size * dt.itemsize == pin["bytes"] and
           digest.hexdigest() == pin["sha256"], f"preflight mismatch: {name}")


def _geometry(rows, mask, valid_time, manifest):
    _check(rows == manifest["rows"] and sorted({r["user"] for r in rows}) == manifest["users"],
           "user or row order differs")
    _check(len({(r["user"], r["stem"], r["start"]) for r in rows}) == len(rows) and
           all(r["fs"] == 2000 and r["start"] % 400 == 0 and r["n_patches"] == 160 for r in rows),
           "duplicate key or invalid grid")
    _check(valid_time.shape == mask.shape[:2] and valid_time.dtype == bool and valid_time.all(),
           "invalid key time")
    _check(mask.dtype == bool and np.all(mask == mask[:, :, :1]), "unequal joint support")
    return mask[:, :, 0].copy()


def _native(path, manifest, mean, std):
    with np.load(path, allow_pickle=False) as z:
        conf = json.loads(str(z["config_json"]))
        _check(bool(z["has_head"]) and int(z["dim"]) == 384 and int(z["n_recordings"]) == 1950 and
               conf["split"] == "val" and conf["which"] == "teacher" and conf["checkpoint_step"] == 49046 and
               conf["checkpoint_sha256"] == manifest["inputs"]["teacher_checkpoint"]["sha256"] and
               not conf["per_side"] and conf["pose_stats_sha256"] == manifest["inputs"]["pose_stats"]["sha256"],
               "teacher or statistics identity")
        rows = json.loads(str(z["meta_json"]))
        y, pred, mask = z["target"], z["pred"], z["mask"]
        pv, scale, keys = z["pose_var"], z["std"], z["key_time_valid"]
    _check(y.shape == pred.shape == mask.shape == (N, 160, 20) and len(rows) == N and
           pred.dtype == y.dtype == pv.dtype == scale.dtype == np.float32 and pv.shape == (N,)
           and scale.shape == (N, 20) and np.all(scale == std) and np.isfinite(pred).all()
           and np.isfinite(y[mask]).all(), "full 160-patch sequences")
    valid = _geometry(rows, mask, keys, manifest)
    hist = manifest["historical_extraction"]
    _check(_array_hash(keys) == hist["key_time_valid_sha256"] and
           _array_hash(y, mask, scale, pv) == hist["targets"]["arrays"] and
           _array_hash(mask[:, CROP]) == hist["targets"]["central_mask"], "historical support or target")
    for name, array in {"target": y[:, CROP], "fm": pred[:, CROP], "support": valid[:, CROP],
                        "mean": mean, "std": std, "pose_var": pv}.items():
        _check_npy(array, manifest["artifacts"][name + ".npy"], name, np.float64 if name == "fm" else None)
    dynamic = np.isfinite(pv) & (pv >= manifest["pose_var_group_threshold"])
    return rows, y, pred, valid, dynamic


def _degrees(a, valid, mean=None, std=None):
    out = np.full((*valid.shape, a.shape[-1]), np.nan)
    if mean is None:
        _check(a.dtype == np.float64 and a.shape == out[:, CROP].shape and
               np.all(np.isfinite(a) == valid[:, CROP, None]), "TEMPONet support or shape")
        np.rad2deg(a, out=out[:, CROP])
    else:
        np.multiply(a, std, out=out, dtype=np.float64)
        out += mean
        np.rad2deg(out, out=out)
    out[~valid] = np.nan
    return out


def _centered(degrees, mask, sd_deg):
    """Center each window/joint on the same valid times and normalize by train SD."""
    n = mask.sum(axis=1)
    x = np.where(mask[:, :, None], degrees, 0)
    mu = x.sum(axis=1) / np.maximum(n, 1)[:, None]
    return np.where((mask & (n >= 2)[:, None])[:, :, None], (x - mu[:, None, :]) / sd_deg, 0)


def _parity(panel, std, reference, acc):
    # Work from the actual returned degrees, independently of the original evaluator.
    sd_deg = np.rad2deg(std.astype(np.float64))
    users = np.array([r["user"] for r in panel["rows"]])
    ref = {r["user"]: r for r in reference["per_user"]}
    _check(set(users) == set(ref), "historical users")
    counts = dict(all=[], dynamic=[])
    scores = {m: {"all": [], "dynamic": [], "moments": []} for m in MODELS}
    for user in sorted(ref):
        take = users == user
        y, mask = panel["y"][take, CROP], panel["valid"][take, CROP]
        dyn = panel["dynamic"][take]
        for group, pick in (("all", mask), ("dynamic", mask & dyn[:, None])):
            n = int(pick.sum() * y.shape[-1])
            counts[group].append(n)
            _check(n > 0 and n == ref[user][group + "_elements"] and
                   pick.any(axis=1).sum() == ref[user][group + "_windows"], f"{user} {group} counts")
        cy = _centered(y[dyn], mask[dyn], sd_deg)
        for model in MODELS:
            p = panel[model][take, CROP]
            _check(np.all(np.isfinite(p) == mask[:, :, None]) and
                   np.all(np.isfinite(y) == mask[:, :, None]), f"{user} {model} finiteness")
            errors = np.abs(np.where(mask[:, :, None], p - y, 0)).sum(axis=(1, 2))
            for group, total in (("all", errors.sum()), ("dynamic", errors[dyn].sum())):
                mae = total / counts[group][-1]
                _check(abs(mae - ref[user][f"{model}_{group}_deg"]) < 1e-10, f"{user} {model} {group} MAE")
                scores[model][group].append(mae)
            cp = _centered(p[dyn], mask[dyn], sd_deg)
            moments = [((cp - cy) ** 2).sum(), (cy * cy).sum(), (cp * cp).sum(), (cy * cp).sum()]
            expected = acc["centered"][model][user]["sums"]
            _check(np.allclose(moments, [expected[k] for k in ("centered", "vary", "varp", "cov")],
                               rtol=1e-11, atol=1e-9), f"{user} {model} centered sums")
            scores[model]["moments"].append(moments)
    levels = {}
    for model, sums in scores.items():
        sse, vy, vp, cov = np.sum(sums["moments"], axis=0)
        levels[model] = dict(E_dyn=float(sse / vy), rho=float(cov / np.sqrt(vy * vp)), r=float(vp / vy))
        for group, n in counts.items():
            levels[model][f"mae_{group}_deg"] = float(np.mean(sums[group]))
            levels[model][f"pooled_mae_{group}_rad"] = float(np.deg2rad(np.average(sums[group], weights=n)))
        for k, score in levels[model].items():
            _check(abs(score - reference["levels"][model][k]["point"]) < 1e-10, f"{model} {k} parity")
    return levels


def load(folder: Path, stats: Path):
    """Return (masked panel in degrees, JSON-compatible audit) or fail before event analysis."""
    folder, stats = Path(folder), Path(stats)
    manifest = _anchor("preflight/manifest.json")
    infer, pins = _anchor("inference/inference.json"), _anchor("prediction_arrays_WORK.json")
    _check(infer["manifest_sha256"] == PINS["preflight/manifest.json"] and infer["units"] == "radians" and
           infer["axes"] == ["cache_window", "patch_6_to_153", "ingest_joint"] and
           manifest["target_unit"] == manifest["fm_unit"] == "standardized per joint", "units or axes")
    sources = {"val.npz": _verify(folder / "val.npz", manifest["inputs"]["cache_val"]),
               "pose_stats.json": _verify(stats, manifest["inputs"]["pose_stats"])}
    for name in ("raw_rad.npy", "ema_rad.npy"):
        sources[name] = _verify(folder / name, pins[name])
        _check(sources[name] == infer["artifacts"][name] and pins[name]["units"] == "radians", name)
    st = json.loads(stats.read_bytes())
    _check(st["split"] == "train" and st["joints"] == manifest["joints"] and
           not (st.get("side_criterion") or {}).get("per_side"), "train statistics or joint order")
    mean, std = (np.asarray(st["all"][k], dtype=np.float32) for k in ("mean", "std"))
    std = np.maximum(std, 1e-6)
    rows, y, fm, valid, dyn = _native(folder / "val.npz", manifest, mean, std)
    panel = dict(rows=rows, joints=manifest["joints"], valid=valid, dynamic=dyn,
                 y=_degrees(y, valid, mean, std), fm=_degrees(fm, valid, mean, std))
    del y, fm
    for name in ("raw", "ema"):
        matrix = np.load(folder / f"{name}_rad.npy", allow_pickle=False, mmap_mode="r")
        panel[name] = _degrees(matrix, valid)
        del matrix
    scores = _parity(panel, std, _anchor("analysis/results.json"), _anchor("analysis/accumulators.json"))
    audit = dict(status="passed", inputs=sources, reference_sha256=PINS, units="degrees", users=len(manifest["users"]),
                 windows=len(rows), dynamic_windows=int(dyn.sum()), joints=panel["joints"], patch_ms=25,
                 pose_var_threshold=manifest["pose_var_group_threshold"], fm_patches=160, paired_crop=[6, 154],
                 valid_patches=dict(left=int(valid[:, :6].sum()), crop=int(valid[:, CROP].sum()),
                                    right=int(valid[:, 154:].sum())), crop_parity=scores)
    return panel, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(load(args.folder, args.stats)[1], indent=2, allow_nan=False))
