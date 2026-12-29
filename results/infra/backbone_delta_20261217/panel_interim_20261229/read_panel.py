"""Descriptive training diagnostics, C0 vs DELTA. Read-only, stdlib Python 3.6+."""
from hashlib import sha256
from itertools import zip_longest
import json
from math import degrees, isclose
import os
from pathlib import Path
from statistics import mean

ARCHIVE = Path(os.environ["WORK"]) / "wearusfm_runs/archive"
C0 = ARCHIVE / "contrastive_targets_long_20261203/C0/19618"
RUN = Path(os.environ["SCRATCH"]) / "wearusfm_runs/contrastive_targets_long_20261203/runs/C0"
DELTA = ARCHIVE / "backbone_delta_20261217/train-start"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def series(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def receipt(root, number, pin):
    p = root / "phase_receipt.json"
    assert digest(p) == pin
    data = read(p)
    assert data["slurm_job_id"] == number and data["endpoint"] == 19618
    assert data["status"] == "PASSED" and not data["errors"]
    for name in ("config.json", "metrics.jsonl", "checkpoint.pt"):
        assert digest(root / name) == data["files"][name]["sha256"], name
    return data["files"]


def inputs():
    assert __debug__
    c = receipt(C0, "67014911", "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168")
    d = receipt(DELTA, "421898", "e452cab7d99792a15e29e76676bc02d94476d36c117fc0659f6beba214da27b5")
    assert digest(RUN / "checkpoint_step0019618.pt") == c["checkpoint.pt"]["sha256"]
    for f in ("config.json", "metrics.jsonl"):
        assert digest(RUN / f) == c[f]["sha256"]
    cfg = read(DELTA / "config.json")
    assert cfg["model"].pop("temporal_delta") is True
    assert cfg == read(C0 / "config.json")
    keys = ("origin_sessions.json", "pose_panel_set.json", "pose_panel.jsonl")
    for f in keys:
        assert digest(DELTA / f) == d[f]["sha256"]
    for f in keys[:2]:
        assert digest(RUN / f) == d[f]["sha256"]
    return {f: {arm: digest(root / f) for arm, root in (("C0", RUN), ("DELTA", DELTA))}
            for f in keys}


def progress():
    sessions = [read(root / "origin_sessions.json") for root in (RUN, DELTA)]
    groups = [(1, 5000), (5001, 10000), (10001, 15000), (15001, 19618), (18619, 19618)]
    bins = {key: [[], []] for key in groups}
    cumulative = {}
    h = sha256()
    n = 0
    pair = zip_longest(series(C0 / "metrics.jsonl"), series(DELTA / "metrics.jsonl"))
    for n, rows in enumerate(pair, 1):
        a, b = rows
        assert n == a["step"] == b["step"] and a["lr"] == b["lr"]
        keys = [[(names[k], trial, start) for k, trial, start in row["origin"]]
                for names, row in zip(sessions, rows)]
        assert len(keys[0]) == 32 and keys[0] == keys[1]
        h.update((json.dumps(keys[0], separators=(",", ":")) + "\n").encode())
        if n in (5000, 19618):
            cumulative[n] = dict(windows=32*n, ordered_origins_sha256=h.hexdigest())
        for (lo, hi), values in bins.items():
            if lo <= n <= hi:
                for v, row in zip(values, rows):
                    v.append(row["pose"])
    assert n == 19618
    return cumulative, [dict(first=lo, last=hi, C0=mean(v[0]), DELTA=mean(v[1]))
                        for (lo, hi), v in sorted(bins.items())]


def panel():
    out = []
    fields = ("user", "session", "window", "n_valid", "n_valid_per_joint", "mse_const", "mae_const")
    pair = zip_longest(series(RUN / "pose_panel.jsonl"), series(DELTA / "pose_panel.jsonl"))
    for i, rows in enumerate(pair):
        a, b = rows
        assert a["step"] == b["step"] == 500*i
        assert a["panel_sha256"] == b["panel_sha256"]
        assert a["pred_var_definition"] == b["pred_var_definition"]
        agg = dict(step=a["step"])
        for arm, row in zip(("C0", "DELTA"), rows):
            windows = row["per_window"]
            assert len(windows) == row["n_windows_valid"] == 256 and row["n_users"] == 32
            assert len({(w["user"], w["session"], tuple(w["window"])) for w in windows}) == 256
            for key in ("mse", "mae_rad", "pred_var"):
                assert isclose(mean(w[key] for w in windows), row[key], abs_tol=1e-8)
            agg[arm] = dict(mse=row["mse"], mae_deg=degrees(row["mae_rad"]), pred_var=row["pred_var"])
        users = {}
        for u, v in zip(a["per_window"], b["per_window"]):
            assert all(u[f] == v[f] for f in fields)
            users.setdefault(u["user"], []).append(degrees(v["mae_rad"]-u["mae_rad"]))
        assert len(users) == 32 and all(len(ds) == 8 for ds in users.values())
        agg["users_lower_mae_DELTA"] = sum(mean(ds) < 0 for ds in users.values())
        out.append(agg)
    assert len(out) == 40
    return out


if __name__ == "__main__":
    hashes = inputs()
    origins, train = progress()
    values = panel()
    print(json.dumps(dict(hashes=hashes, origins=origins, step_mean_pose_loss=train,
                          train_student_panel=values), allow_nan=False, separators=(",", ":")))
