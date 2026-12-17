"""CE19. Separate local CPU replication of pose only. Never creates a SLURM or extraction receipt.

Run with PYTHONPATH pointing at src and scripts of the clean DEPLOY worktree.
Arguments: parent of the three local cache folders, new output folder, then
one or more arms in sequence or 'report' to check and combine their receipts.
"""
from pathlib import Path
import argparse
import platform
import re
import subprocess
from time import perf_counter

import torch
from release import contrastive_long_jobs as L
from release import eval19618_binding as B
from release import eval19618_extract as X
from release import eval19618_pose as P

Q = P.Q
require, read = P.require, Q.read_json
ROOT = Path(__file__).resolve().parents[2]
DEPLOY = "be9aef3169bc55926a33b9ab3bd73696f92c4ad4"
EVIDENCE = "d1bc4489d3cdc32ebb3a1743e81064a80de4da02"
RULE = "a99c9be94da43f7e7d2918681dde3eeb79d68d50"
SRC = ROOT / "results/infra/contrastive_targets_20261118/evaluation_19618_20261216/pose_execution_20261216"
REMOTE = Path("/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/results/contrastive-eval19618-20261216")
FILES = {"train": "train_subset.npz", "val": "val.npz"}
TOLERANCE = 1e-6
SCOPE = "descriptive_local_cpu_pose_19618_only"


def binding():
    require(P._head() == DEPLOY, "wrong frozen reader")
    signed = B.require_binding()
    for commit, path in [(EVIDENCE, SRC), (RULE, ROOT / "docs/contrastive_pose_recovery_20261217.md")]:
        subprocess.run(["git", "diff", "--exit-code", "--quiet", commit, "--", str(path)], cwd=ROOT, check=True)
    g1 = read(SRC / "analysis/g1/g1.json")
    require(g1["status"] == "PASSED" and g1["dose_evaluated"] == 19618 and
            signed["deployment"] == DEPLOY and g1["parents"] == signed["parents"], "G-1 mismatch")
    for a in P.ARMS:
        require(g1["verified_archives"][a + "-19618"] == signed["parents"][a] and
                B.accounting_line(a, 19618) in g1["sacct"], "unverified parent")
    return signed


def cn_teacher(directory, parent):
    raw = (directory / "phase_receipt.json").read_bytes()
    require(B.parent_pin("CN", 19618, raw) == parent, "wrong CN parent")
    receipt = read(directory / "phase_receipt.json")
    for name in ("config.json", "release.json", "summary.json", "checkpoint.pt"):
        Q.verify_file(directory / name, parent[name], receipt["files"][name]["bytes"])
    release, summary = read(directory / "release.json"), read(directory / "summary.json")
    recipe = X._recipe("CN")
    require(release["arm"] == "CN" and release["phase"] == "resume" and
            read(directory / "config.json") == recipe and summary["steps"] == 19618 and
            summary["stopped"] == "max_steps" and summary["world_size"] == 4 and
            summary["contrastive"]["config"] == recipe["contrastive"] and
            summary["contrastive"]["optimizer_updates"] == 19618, "CN configuration or dose differs")
    # Only load the trusted, G-1 authenticated WORK archive. It contains RNG objects.
    L.checked_checkpoint(directory, "CN", 19618, release)
    cp = torch.load(str(directory / "checkpoint.pt"), map_location="cpu", mmap=True, weights_only=False)
    require(cp["config"] == recipe and cp["pose_stats_sha256"] == summary["pose_stats_sha256"] == Q.E.STATS_SHA,
            "wrong CN checkpoint or statistics")
    _, guard = X._load_ema(X.config_from_dict(recipe), cp["teacher"], summary["contrastive"]["final_teacher_sha256"])
    return guard


def inputs(arm, directory, signed):
    parent = signed["parents"][arm]
    common = X._identity(arm, "pose", parent["checkpoint.pt"], DEPLOY)
    control = SRC / "control" / (arm + "-pose")
    if arm == "CN":
        start = read(control / "start.json")
        require(start["binding"] == signed and str(start["slurm_job_id"]) == "110247" and
                "110247|CE19-CN-pose-20261216|TIMEOUT|" in (SRC / "accounting.psv").read_text(),
                "unexpected CN execution")
        meta = SRC / "CN-pose"
        evidence = (meta / "integrity-CN.txt").read_text()
        pins = {k: v for v, k in re.findall(r"^([0-9a-f]{64})  (\S+)$", evidence, re.M)}
        sizes = {k: int(v) for k, v in re.findall(r"^(\S+\.npz) (\d+) ", evidence, re.M)}
        Q.verify_file(meta / "benchmark.json", pins["benchmark.json"])
        pilot = read(meta / "benchmark.json")
        require(pilot["passed"] and pilot == X._projection("pose", pilot["records"], pilot["elapsed_s"],
                                                         X.WALL["pose"]), "CN pilot mismatch")
        guard = cn_teacher(directory, parent)
    else:
        meta = control / "metadata"
        passed = read(control / "passed.json")
        pins = read(SRC / "products.json")[arm + "-pose"]
        require(passed["status"] == "PASSED" and passed["binding"] == signed and
                {k: v["sha256"] for k, v in passed["outputs"].items()} == pins, "extraction not authenticated")
        sizes = {k: v["bytes"] for k, v in passed["outputs"].items()}
        Q.verify_file(meta / "receipt.json", pins["receipt.json"])
        receipt = read(meta / "receipt.json")
        require(receipt["complete"] and receipt["checkpoint_unchanged"] and
                all(receipt[k] == v for k, v in common.items()), "wrong reference arm")
        guard = receipt["checkpoint_guard"]
    frozen = X._references("pose")
    caches = {}
    for split, name in FILES.items():
        cp = L.ARCHIVE / arm / "19618/checkpoint.pt"
        details = X._details(frozen[split], "pose", cp, DEPLOY)
        cache = {"path": str(REMOTE / (arm + "-pose") / name), "sha256": pins[name], "bytes": sizes[name]}
        if arm != "CN":
            row = receipt["outputs"][split]
            require(all(row[k] == v for k, v in cache.items()), "wrong archived cache")
        side = name + ".provenance.json"
        missing = arm == "CN" and split == "val"
        if not missing:
            Q.verify_file(meta / side, pins[side])
            require(read(meta / side) == X._provenance(cache, common, details), "sidecar mismatch")
        caches[split] = {**cache, "sidecar_sha256": None if missing else pins[side],
                         "validation": "local_cpu", "n_windows": details["n_windows"]}
    return {"checkpoint_sha256": parent["checkpoint.pt"], "checkpoint_guard": guard,
            "caches": caches, "gpu_receipt": arm != "CN", "gpu_job_state": "TIMEOUT" if arm == "CN" else "COMPLETED"}


def validate_caches(directory, info, refs):
    frozen = X._references("pose")
    before = {}
    for split, name in FILES.items():
        row = info["caches"][split]
        local = directory / name
        before.update(Q.verify_file(local, row["sha256"], row["bytes"]))
        cp = L.ARCHIVE / directory.name / "19618/checkpoint.pt"
        X._pose_cache(local, X._details(frozen[split], "pose", cp, DEPLOY))
        P._inspect({"path": str(local)}, split, DEPLOY, refs[split])
        print(directory.name, split, "validated", flush=True)
    return before


def reference_check(arm, cell, old, refs):
    if arm == "CN":
        return None
    original = SRC / "analysis" / (arm + "-ridge") / "report.json"
    digest = read(SRC / "products.json")[arm + "-ridge"]["report.json"]
    Q.verify_file(original, digest)
    other = read(original)["cell"]
    P._verify_cell(other, arm, cell["checkpoint_sha256"], old, refs)
    actual, base = P._metrics(cell), P._metrics(other)
    require(all(actual[k] == base[k] for k in ("alpha", "users", "windows", "valid_elements")),
            "Leonardo selection or support mismatch")
    delta = {k: abs(actual[k] - base[k]) for k in ("E_dyn", "correlation", "variance_ratio", "mae_rad")}
    require(all(d <= TOLERANCE for d in delta.values()), "cross-platform tolerance exceeded")
    return {"leonardo_report_sha256": digest, "same_alpha_and_support": True, "absolute_differences": delta,
            "tolerance": TOLERANCE}


def fit(arm, root, out, signed):
    start = perf_counter()
    directory = root / arm
    old, refs = P.history()
    info = inputs(arm, directory, signed)
    runtime = Q.runtime_identity(DEPLOY)
    require(set(runtime["threads"].values()) == {"8"} and runtime["torch_threads"] == 8, "wrong thread count")
    before = validate_caches(directory, info, refs)
    train = Q.read_data({"path": str(directory / FILES["train"])})
    w, b, fitting = P._ridge(train, old["cells"][P.HISTORICAL]["fit"]["selection"]["fold_users"])
    del train
    val = Q.read_data({"path": str(directory / FILES["val"])})
    predicted = Q.predict(val["lat"], val["lengths"], w, b)
    del val["lat"]
    cell = {"complete": True, "arm": arm, "which": "teacher", "pre_projection": True,
            "checkpoint_step": P.STEP, "checkpoint_sha256": info["checkpoint_sha256"],
            "fit": fitting, "analysis": Q.summarize(val, predicted)}
    del val, predicted
    P._verify_cell(cell, arm, info["checkpoint_sha256"], old, refs)
    reference = reference_check(arm, cell, old, refs)
    after = {}
    for split, name in FILES.items():
        row = info["caches"][split]
        after.update(Q.verify_file(directory / name, row["sha256"], row["bytes"]))
    require(after == before, "cache changed during fit")
    result = {"scope": SCOPE, "evidence": EVIDENCE, "rule": RULE, "inputs": info,
              "hashes_verified_before_and_after": True, "runtime": runtime,
              "platform": [platform.system(), platform.machine()], "cell": cell,
              "reproduction": reference, "elapsed_s": perf_counter() - start}
    P._write(out / (arm + ".json"), result)
    print(arm, "verified", result["elapsed_s"], flush=True)


def combine(out, signed):
    old, refs = P.history()
    checkpoints = {arm: signed["parents"][arm]["checkpoint.pt"] for arm in P.ARMS}
    cells, pins, controls = {}, {}, {}
    same_context = None
    for arm, cp in checkpoints.items():
        path = out / (arm + ".json")
        row = read(path)
        require((row["scope"], row["evidence"], row["rule"]) == (SCOPE, EVIDENCE, RULE)
                and row["hashes_verified_before_and_after"] is True and row["inputs"]["checkpoint_sha256"] == cp
                and row["inputs"]["gpu_receipt"] == (arm != "CN"), "invalid CPU receipt")
        require(row["runtime"]["code_sha"] == DEPLOY, "wrong local reader")
        context = (row["platform"], row["runtime"])
        if same_context is None:
            same_context = context
        require(context == same_context, "mixed local environments")
        cells[arm] = row["cell"]
        P._verify_cell(cells[arm], arm, cp, old, refs)
        control = reference_check(arm, cells[arm], old, refs)
        require(row["reproduction"] == control, "invalid reference check")
        if control is not None:
            controls[arm] = control
        pins[arm] = {"path": path.name, "sha256": P.sha(path)}
    require(set(controls) == {"C0", "CR"}, "missing cross-platform check")
    result = {**P._summary(cells, old), "cells": cells, "fit_reports": pins, "code_sha": DEPLOY,
              "recovery": {"scope": SCOPE, "rule": RULE, "evidence": EVIDENCE, "controls": controls,
                           "cn_slurm": "110247 TIMEOUT", "cn_gpu_receipt_available": False,
                           "production_release": False}}
    P._write(out / "report.json", result)
    verified = P.verify_report(out, checkpoints)
    with (out / "report.md").open("x", encoding="utf-8") as f:
        f.write("> Recupero su CPU locale del 17/12. Il job CN 110247 resta in TIMEOUT. "
                "La verifica locale della cache di validazione non sostituisce la ricevuta GPU mancante. "
                "Queste stime restano separate dalla valutazione congiunta.\n\n")
        f.write(P._markdown(verified))
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("actions", nargs="+", choices=(*P.ARMS, "report"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    signed = binding()
    for action in args.actions:
        if action == "report":
            combine(args.out, signed)
        else:
            fit(action, args.cache_root, args.out, signed)


if __name__ == "__main__":
    main()
