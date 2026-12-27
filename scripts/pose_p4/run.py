"""Run one stage in the immutable P4 checkout, using verified parent receipts."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from wearusfm.harness.fm_features import load_model
from scripts.real_pose_paired.geometry import digest, require
from . import adapt, data, launch, metrics


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def resource_gate(times, inference, memory_fraction, recipe, ndev):
    """Project both arms before either fit. Include a separate fixed I/O allowance."""
    require(set(times) == {"mse", "l1"} and all(
        math.isfinite(x) and x > 0 for x in [*times.values(), inference, memory_fraction]), "benchmark inputs")
    projected = {arm: 900 + 1.5 * (cost * recipe["steps"] + inference * ndev)
                 for arm, cost in times.items()}
    projected["evaluate"] = 3600 + 1.5 * (3 * inference * 18548)
    limits = {"mse": 17700, "l1": 17700, "evaluate": 14100}
    return dict(projected_s=projected, limits_s=limits, memory_fraction=memory_fraction,
                passed=memory_fraction <= .85 and all(projected[k] <= v for k, v in limits.items()))


def select(arms, recipe):
    """Lock endpoints and the primary before reading any outer data."""
    a, b = arms["mse"], arms["l1"]
    for k in ("fit", "dev", "context", "parents", "initial_sha256"):
        require(a[k] == b[k], "unpaired " + k)
    for k in ("order_sha256", "stream_sha256", "trainable"):
        require(a["training"][k] == b["training"][k], "training mismatch " + k)
    require(a["internal"]["stream_sha256"] == b["internal"]["stream_sha256"], "dev mismatch")
    users = a["dev"]["users"]
    require(len(set(users)) == len(users) == 12 and set(users).isdisjoint(a["fit"]["users"]),
            "internal users")
    scores, counts = {}, {}
    for arm, row in arms.items():
        training = row["training"]
        require(row["stage"] == arm and training["steps"] == recipe["steps"]
                and training["windows"] == recipe["steps"] * recipe["batch"], "dose")
        people = row["internal"]["per_user"]
        require(set(users) == set(people), "dev coverage")
        counts[arm] = [people[u]["elements"] for u in users]
        values = [people[u]["mae_deg"] for u in users]
        require(min(counts[arm]) > 0 and all(math.isfinite(v) and v >= 0 for v in values), "dev support")
        scores[arm] = float(np.mean(values))
    require(counts["mse"] == counts["l1"], "different held support")
    return dict(selected="mse" if scores["mse"] <= scores["l1"] else "l1",
                dev_mae_deg=scores, checkpoints={k: v["artifacts"]["model.pt"] for k, v in arms.items()},
                context=a["context"], split="internal_train_only")


def numerical_context():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.device_count() == 1, "one GPU required")
    prop = torch.cuda.get_device_properties(0)
    require("A100" in prop.name, "expected A100")
    return dict(gpu=prop.name, memory=prop.total_memory, capability=list(torch.cuda.get_device_capability()),
                cuda=torch.version.cuda, torch=str(torch.__version__), numpy=np.__version__, tf32=False)


def teacher(plan, device):
    path = Path(plan["work"]) / plan["teacher"]
    require(digest(path) == plan["teacher_sha256"], "teacher digest")
    torch.manual_seed(plan["recipe"]["seed"])
    model = load_model(str(path), device=device, which="teacher")
    c = model.cfg
    require((c.dim, c.window_ms, c.tokenizer_activation, c.k_latents, c.patch_ms) == (384, 100, "gelu", 64, 25)
            and model.pose_head is not None, "teacher architecture")
    return model


def read_parent(root, stage, expected, code, plan_hash):
    folder = root / stage
    path = folder / "receipt.json"
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "parent digest " + stage)
    row = json.loads(raw)
    require(row["stage"] == stage and row["complete"] is True and row["code_sha"] == code
            and row["plan_sha256"] == plan_hash and row["job_id"].isdigit(), "parent identity")
    for name, sha in row["artifacts"].items():
        require(Path(name).name == name and digest(folder / name) == sha, "parent artifact " + name)
    return row


def benchmark(plan, fit, dev, context):
    recipe = plan["recipe"]
    times, warm, stream = {}, {}, {}
    inference = []
    torch.cuda.reset_peak_memory_stats()
    for arm in ("mse", "l1"):
        model = teacher(plan, "cuda")
        stats = adapt.train(model, fit, recipe, arm, "cuda", bench=True)
        warm[arm] = stats
        stream[arm] = stats["stream_sha256"]
        times[arm] = stats["seconds_per_update"]
        # Exclude worker start-up from the steady inference estimate by timing
        # whole batches after the first eight, with I/O inside the timer.
        it = iter(adapt.loader(dev, recipe))
        require(len(dev) >= 40 * recipe["batch"], "too little dev for timing")
        with torch.inference_mode():
            for i in range(40):
                if i == 8:
                    torch.cuda.synchronize()
                    t0 = time.monotonic()
                pred = adapt.forward(model, next(it), dev, "cuda")
                require(torch.isfinite(pred).all().item(), "benchmark prediction")
            torch.cuda.synchronize()
            inference.append((time.monotonic()-t0) / (32*recipe["batch"]))
        del model, it
        gc.collect()
    require(stream["mse"] == stream["l1"], "benchmark batches differ")
    peak = torch.cuda.max_memory_reserved()
    gate = resource_gate(times, max(inference), peak / context["memory"], recipe, len(dev))
    return dict(gate=gate, timing=warm, inference_s_per_window=inference, peak_reserved_bytes=peak)


def check_panel(result, valid):
    reference = result["levels"]["teacher"]
    require(valid.shape == (18548, 160) and valid[:, 6:154].any(axis=1).sum() == 16647 and
            valid[:, 6:154].sum()*20 == 41195100, "P1 support")
    require(abs(reference["mae_deg"]["point"]-14.1586279047364) < 1e-8 and
            abs(reference["level_mae_deg"]["point"]-11.624831969857649) < 1e-8 and
            abs(reference["E_dyn"]["point"]-0.7786289843513976) < 1e-8, "historical teacher mismatch")


def assessment(plan, root, selection, arms, out):
    lock = select(arms, plan["recipe"])
    require(selection["lock"] == lock, "selection mismatch")
    models = {}
    for key in ("teacher", "mse", "l1"):
        model = teacher(plan, "cuda")
        if key != "teacher":
            path = root/key/"model.pt"
            require(digest(path) == lock["checkpoints"][key], "checkpoint changed")
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models[key] = model
    val = data.validation_set()
    for split in ("fit", "dev"):
        require(set(val.users).isdisjoint(arms["mse"][split]["users"]), "outer leakage")
    predictions, runtime = adapt.predict(models, val, plan["recipe"], "cuda")
    difference = np.abs(predictions["teacher"]-val.teacher_rad)
    require(np.max(difference) <= .0005 and np.mean(difference) <= .00002, "teacher replay differs")
    parity = dict(max_abs_rad=float(difference.max()), mean_abs_rad=float(difference.mean()))
    predictions["teacher"] = val.teacher_rad
    result = metrics.evaluate(val.target_rad, predictions, val.valid, val.users,
                              val.pose_var, val.std, lock["selected"])
    check_panel(result, val.valid)
    result.update(lock=lock, outer="val_mixed_User_User-Stage", official_test=False,
                  criteria_commit=plan["criteria_commit"], teacher_replay=parity, split=val.audit)
    # Keep adapted arrays on WORK only. Recompute summary from per-user moments on collection.
    for arm in ("mse", "l1"):
        np.save(out/(arm+".npy"), predictions[arm], allow_pickle=False)
    write_json(out/"report.json", result)
    return dict(primary=result["primary"], promote=result["promote"], inference=runtime, parity=parity)


def execute(stage, plan, parents, root, code, ph, out):
    recipe = plan["recipe"]
    def read(k, sha):
        return read_parent(root, k, sha, code, ph)
    previous = {k: read(k, sha) for k, sha in parents.items()}
    if stage == "index":
        require(digest(Path(plan["work"])/plan["teacher"]) == plan["teacher_sha256"], "teacher")
        fit, dev = data.training_sets()
        data.save_index(fit, dev, out/"index.json")
        return dict(fit=fit.audit, dev=dev.audit)
    if stage == "select":
        return dict(lock=select(previous, recipe))
    context = numerical_context()
    if stage == "evaluate":
        selection = previous["select"]
        require(selection["lock"]["context"] == context, "evaluation context")
        arms = {k: read(k, sha) for k, sha in selection["parents"].items()}
        return assessment(plan, root, selection, arms, out)
    if stage == "bench":
        index = previous["index"]
    else:
        bench = previous["bench"]
        require(bench["context"] == context and bench["gate"]["passed"] is True, "resource gate or GPU mismatch")
        index = read("index", bench["parents"]["index"])
    fit, dev = data.load_index(root/"index/index.json")
    require(fit.audit == index["fit"] and dev.audit == index["dev"], "index mismatch")
    result = dict(context=context, fit=fit.audit, dev=dev.audit)
    if stage == "bench":
        result.update(benchmark(plan, fit, dev, context))
    else:
        model = teacher(plan, "cuda")
        stats = adapt.train(model, fit, recipe, stage, "cuda")
        _, internal = adapt.predict({"adapted": model}, dev, recipe, "cuda")
        torch.save(model.state_dict(), out/"model.pt")
        result.update(training=stats, internal=internal, initial_sha256=plan["teacher_sha256"])
    return result


def main():
    env = os.environ
    stage, code = env["P4_STAGE"], env["WEARUSFM_CODE_SHA"]
    pins = env["P4_PINS"]
    parents = {} if pins == "none" else dict(p.split(":") for p in pins.split("+"))
    raw = (launch.REPO/launch.PLAN).read_bytes()
    ph = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    job = launch.check(plan, code, stage, parents)
    require(env["CAMPAIGN"] == launch.CAMPAIGN and env["CAMPAIGN_SHA"] == code and
            env["SLURM_JOB_PARTITION"] == ("boost_usr_prod" if job["gpus"] else "lrd_all_serial") and
            env["SLURM_JOB_NUM_NODES"] == env["SLURM_NTASKS"] == "1" and
            launch.REPO == Path(plan["work"])/"wearusfm_campaigns"/launch.CAMPAIGN and
            env["EXPECTED_SHA"] == code and env["SLURM_JOB_NAME"] == job["id"] and
            int(env["SLURM_CPUS_PER_TASK"]) == job["cpus"] and
            int(env["SLURM_MEM_PER_NODE"]) == job["mem_gib"]*1024 and stage != "checkout", "allocation")
    root = Path(plan["work"])/"wearusfm_runs/results"/launch.CAMPAIGN
    out = root/stage
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    result = execute(stage, plan, parents, root, code, ph, out)
    result.update(stage=stage, code_sha=code, plan_sha256=ph, job_id=env["SLURM_JOB_ID"],
                  complete=True, parents=parents, wall_seconds=time.monotonic()-start,
                  artifacts={p.name: digest(p) for p in out.iterdir()})
    write_json(out/"receipt.json", result)
    print(json.dumps(dict(stage=stage, sha256=digest(out/"receipt.json"), gate=result.get("gate"))), flush=True)


if __name__ == "__main__":
    main()
