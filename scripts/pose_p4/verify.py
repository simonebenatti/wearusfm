"""Mac collection check. Use copies of receipts and report only, never raw EMG or pose."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from . import launch


def check(ok, name):
    if not ok:
        raise ValueError(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_interval(row, x):
    good = np.isfinite(x)
    check(int((~good[1:]).sum()) == row["invalid_replicates"] and
          bool(good.all()) == row["evaluable"], "bootstrap support")
    if good[0]:
        np.testing.assert_allclose(row["point"], x[0], atol=1e-10, rtol=0)
    else:
        check(row["point"] is None, "undefined point")
    if good.all():
        np.testing.assert_allclose(row["ci95"], np.quantile(x[1:], [.025, .975]), atol=1e-10, rtol=0)
    else:
        check(row["ci95"] is None, "undefined interval")


def recalculate(report, selected):
    """Use bootstrap multiplicities rather than reindexing per-user arrays."""
    rows = report["per_user"]
    ids = sorted(rows)
    check(len(ids) == 15 and report["selected"] == selected and report["primary"] == selected+"_minus_teacher",
          "primary or panel")
    samples = np.random.default_rng(20261221).integers(15, size=(10000, 15))
    check(report["bootstrap"] == dict(users=ids, seed=20261221, draws=10000, unit="user",
          draw_sha256=hashlib.sha256(samples.astype("<i8").tobytes()).hexdigest()), "draws")
    weights = np.vstack([np.ones(15), *(np.bincount(s, minlength=15) for s in samples)])
    target = weights @ np.array([rows[u]["target_ss"] for u in ids])
    mae, sse = {}, {}
    for model in ("mse", "l1", "teacher"):
        stats = report["levels"][model]
        for field in ("mae_deg", "level_mae_deg"):
            values = weights @ np.array([rows[u][field][model] for u in ids]) / 15
            check_interval(stats[field], values)
            if field == "mae_deg":
                mae[model] = values
        sse[model] = weights @ np.array([rows[u]["centered_error_ss"][model] for u in ids])
        with np.errstate(divide="ignore", invalid="ignore"):
            check_interval(stats["E_dyn"], sse[model] / target)
    names = {"mse_minus_teacher", "l1_minus_teacher", "l1_minus_mse"}
    check(set(report["comparisons"]) == names, "contrasts")
    for name in names:
        arm, ref = name.split("_minus_")
        c = report["comparisons"][name]
        check(c["primary"] == (name == report["primary"]), "primary flag")
        check_interval(c["delta_mae_deg"], mae[arm] - mae[ref])
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.where(target > 0, 100*(1-sse[arm]/sse[ref]), np.nan)
        check_interval(c["G_percent"], gain)
    primary = report["comparisons"][report["primary"]]
    d, g = primary["delta_mae_deg"], primary["G_percent"]
    practical = d["point"] <= -.30 and d["ci95"][1] < 0
    safe = g["evaluable"] and g["ci95"][0] > -2
    check((primary["mae_decision"] == "practical_benefit") == practical and
          (primary["dynamics_decision"] == "non_inferior") == safe and
          report["promote"] == (practical and safe), "decision")


def verify(folder, code, last):
    raw = subprocess.check_output(["git", "show", f"{code}:{launch.PLAN}"], cwd=launch.REPO)
    plan = json.loads(raw)
    receipts, ids = {}, set()
    for stage in ("index", "bench", "mse", "l1", "select", "evaluate"):
        path = folder / stage / "receipt.json"
        row = json.loads(path.read_bytes())
        launch.check(plan, code, stage, row["parents"])
        check(row["code_sha"] == code and row["plan_sha256"] == hashlib.sha256(raw).hexdigest()
              and row["complete"] is True and row["stage"] == stage and row["job_id"].isdigit()
              and row["job_id"] not in ids, stage+" identity")
        ids.add(row["job_id"])
        for parent, value in row["parents"].items():
            check(value == sha(folder/parent/"receipt.json"), "receipt "+parent)
        receipts[stage] = row
    check(last == sha(folder/"evaluate/receipt.json"), "final log digest")
    check(receipts["bench"]["gate"]["passed"] is True, "gate")
    path = folder/"evaluate/report.json"
    check(sha(path) == receipts["evaluate"]["artifacts"]["report.json"], "report digest")
    report = json.loads(path.read_bytes())
    lock = receipts["select"]["lock"]
    check(report["lock"] == lock and report["official_test"] is False
          and report["criteria_commit"] == plan["criteria_commit"], "report identity")
    for arm in ("mse", "l1"):
        row = receipts[arm]
        people = row["internal"]["per_user"]
        check(len(people) == 12 and set(people) == set(row["dev"]["users"])
              and set(people).isdisjoint(row["fit"]["users"])
              and row["initial_sha256"] == plan["teacher_sha256"]
              and row["artifacts"]["model.pt"] == lock["checkpoints"][arm], arm+" checkpoint")
        value = np.mean([people[u]["mae_deg"] for u in sorted(people)])
        check(abs(value - lock["dev_mae_deg"][arm]) < 1e-12, arm+" internal score")
    scores = lock["dev_mae_deg"]
    selected = "mse" if scores["mse"] <= scores["l1"] else "l1"
    check(selected == lock["selected"], "selection")
    rows = list(report["per_user"].values())
    check(sum(r["elements"] for r in rows) == 41195100 and
          sum(r["supported_windows"] for r in rows) == 16647, "historical coverage")
    recalculate(report, selected)
    check(all(report[k] == receipts["evaluate"][k] for k in ("primary", "promote")), "outcome")
    return dict(verified=True, job_ids=sorted(ids), report_sha256=sha(path), primary=report["primary"],
                promote=report["promote"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("release_sha")
    parser.add_argument("evaluation_receipt_sha")
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.release_sha, args.evaluation_receipt_sha)))
