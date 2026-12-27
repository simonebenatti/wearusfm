"""Verify the four small JSON outputs locally, without loading model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from . import data
from .launch import CAMPAIGN, PLAN, REPO, check_release


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify(folder, sha, job, receipt_hash):
    raw = (folder / "receipt.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == receipt_hash, "wrong receipt")
    receipt = json.loads(raw)
    check(receipt["job_id"] == job and receipt["campaign"] == CAMPAIGN and receipt["code_sha"] == sha
          and receipt["status"] == "complete" and receipt["split"] == "val" and receipt["official_test"] is False
          and receipt["seed"] == 20261227 and receipt["epochs"] == 24
          and receipt["bootstrap"] == dict(unit="user", seed=20261221, draws=10000), "identity")
    plan = subprocess.check_output(["git", "show", f"{sha}:{PLAN}"], cwd=REPO)
    check_release(json.loads(plan))
    check(hashlib.sha256(plan).hexdigest() == receipt["plan_sha256"], "plan hash")
    files = {}
    for f in ("audit.json", "report.json", "fits.json"):
        raw = (folder / f).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == receipt["artifacts"][f], f)
        files[f] = json.loads(raw)
    for split, expected in (("train", 528), ("val", 3908)):
        audit = files["audit.json"][split]
        check(audit["cache_sha256"] == data.SHA256[split] and audit["users_sha256"] == data.USERS_SHA[split]
              and audit["checkpoint_sha256"] == data.IDENTITY["checkpoint_sha256"]
              and audit["adjacent_pairs"] == expected, "input identity")
    fits = files["fits.json"]
    check(all(fits["reset"][k] == fits["memory"][k] for k in ("init", "order", "updates", "parameters"))
          and fits["memory"]["updates"] > 0 and fits["memory"]["carry"] and not fits["reset"]["carry"]
          and all(len(fit["loss_deg"]) == 24 and np.isfinite(fit["loss_deg"]).all() for fit in fits.values()), "fits")
    report = files["report.json"]
    for name in ("all", "history", "boundary_325ms"):
        group = report[name]
        all_rows = group["per_user"]
        check(data._digest(sorted(all_rows)) == data.USERS_SHA["val"], "wrong validation users")
        for key in ("points", "windows", "supported"):
            check(sum(r[key] for r in all_rows.values()) == group[key], "coverage")
        users = [k for k in sorted(all_rows) if all_rows[k]["points"]]
        n = len(users)
        check(n == group["users"] and (n > 0 or name == "boundary_325ms"), "support")
        if not n:
            continue
        idx = np.random.Generator(np.random.PCG64(20261221)).integers(n, size=(10000, n))
        check(hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest() == group["draw_sha256"], "bootstrap")
        cols = {k: np.array([all_rows[u]["mae_deg"][k] for u in users]) for k in ("memory", "native", "off", "reset")}
        for k in ("native", "off", "reset"):
            cols["vs_" + k] = cols["memory"] - cols[k]
        for k, col in cols.items():
            saved = group["estimates"][k]
            lo, hi = np.quantile(col[idx].mean(axis=1), [.025, .975])
            np.testing.assert_allclose([saved["mean"], *saved["ci95"]], [col.mean(), lo, hi], rtol=0, atol=1e-10)
    check(report["all"]["points"] == 41195100 and report["history"]["windows"] == 3908
          and report["all"]["supported"] == 16647
          and abs(report["all"]["estimates"]["native"]["mean"] - 14.158627904736402) < 1e-8, "parity")
    est = report["history"]["estimates"]
    primary = est["vs_reset"]
    expected = "inconclusive"
    if report["history"]["users"] < 15:
        expected = "descriptive_only"
    elif primary["mean"] >= .3 and primary["ci95"][0] > 0:
        expected = "worse_than_reset"
    elif primary["mean"] <= -.3 and primary["ci95"][1] < 0:
        expected = ("memory_signal" if max(est["vs_native"]["ci95"][1], est["vs_off"]["ci95"][1]) < 0
                    else "reset_only_advantage")
    check(expected == report["decision"], "verdict")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    for arg in ("sha", "job", "receipt_hash"):
        cli.add_argument(arg)
    print(verify(**vars(cli.parse_args())))
