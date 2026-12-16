"""One frozen 19,618 teacher per job. No training, no submission, no old cache paths.

The outer runner admits the three authentic WORK parents together. This module
validates each loaded EMA, strips its *training-only* projector and uses the
historical readers, input signatures and row order for both the pilot and caches.
"""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import logsquare_infer_benchmark as B
from contrastive_prepare import config_from_dict
from release import contrastive_long_evidence as H
from release import eval19618_plan as Plan
from wearusfm.model.fm import WearUsFM
from wearusfm.training.contrastive_objectives import attach_contrastive_head
from wearusfm.training.pairing import state_sha256


E, P, R, require = B.E, B.P, B.R, B.require
C, Q, I = E.C, E.Q, E.I
TOKEN = E.REPO / Plan.T
HISTORY = TOKEN / "completed_19618"
BENCH = E.REPO / "results/infra/logsquare_inference_20261105/completed/receipt.json"
EXTRACT_SHA = "a01799f892d473769a8770beefafd96d0a46896968bee98d2c5de3376eb9e660"
HISTORICAL = {"train": "33b619b567dd35e905db14a89b179b3ee5cde5a8daf9b050fe65be5737869b2a",
              "val": "c1bb472068d25720182d43a21d3929d25d05b08093b52d44403ed77ae2549435",
              "classification": "f31740a55a6b2e66795725b8fba8e861ebfa477722f4e44ed84d9ae1bcd07a06",
              "benchmark": "7e6e665eb4fb321b81266d0f35806c61814958e758c236a8266baae945db4e9a"}
SCIENCE = "results/infra/contrastive_targets_20261118/plan.json"
PLAN_SHA = Plan.PROTOCOL[SCIENCE]
WALL = {"pose": 3600, "p1": 2700, "p2": 3600}
NAMES = {"pose": ("train", "val"), **E.DATASETS}
PROJECTOR = sorted(f"contrastive_head.layers.{i}.{k}" for i in (0, 2) for k in ("weight", "bias"))


def _plan():
    H.checked_json(E.REPO / SCIENCE, PLAN_SHA)
    plan = H.checked_json(TOKEN / "extraction_plan_19618.json", EXTRACT_SHA)
    plan["inputs"]["splits"]["path"] = str(E.REPO / plan["inputs"]["splits"]["path"])
    return plan


def _references(task):
    if task == "pose":
        return {k: H.checked_json(HISTORY / f"pose/T100-G/{k}.provenance.json", HISTORICAL[k])
                for k in NAMES[task]}
    data = H.checked_json(HISTORY / "classification/collection_summary.json", HISTORICAL["classification"])
    return {k: data["cells"]["T100-G"][task]["datasets"][k]["provenance"] for k in NAMES[task]}


def check_inputs(task):
    """Login-safe: only hash six small inputs and check directory availability."""
    require(task in NAMES, "unregistered extraction task")
    plan = _plan()
    roots = plan["paths"]
    folders = {"pose": [roots["processed_root"], roots["pose_root"]], "p1": roots["roots"],
               "p2": [*roots["epn_roots"], roots["uci_root"]]}[task]
    require(all(Path(p).is_dir() for p in folders), "missing data root for " + task)
    require(set(plan["inputs"]) == E.INPUTS, "incomplete historical input list")
    return {k: E.pin_file(pin) for k, pin in plan["inputs"].items()}


def _recipe(arm):
    require(arm in Plan.ARMS, "unregistered teacher arm")
    return H.checked_recipes()[1][f"{arm}.19618.config.json"]


def _load_ema(cfg, teacher, expected):
    require(state_sha256(teacher) == expected, "teacher differs from training summary")
    require(all(torch.isfinite(t).all().item() for t in teacher.values()), "nonfinite teacher tensor")
    model = attach_contrastive_head(WearUsFM(cfg.model))
    model.load_state_dict(teacher, strict=True)
    # GELU and the actual support size are not recorded as tensor keys.
    require(model.cfg == cfg.model and model.tokenizer.tokenizer_activation == "gelu"
            and model.tokenizer.window_s == .100, "wrong T100-G activation/window")
    require(state_sha256(model.state_dict()) == expected, "teacher changed on load")
    gain = float(model.tokenizer.fe_gain)
    require(gain > 0 and math.isfinite(gain), "invalid stored tokenizer gain")
    excluded = sorted(k for k in teacher if k.startswith("contrastive_head."))
    require(excluded == PROJECTOR, "unexpected projector schema")
    del model.contrastive_head
    model.requires_grad_(False).eval()
    retained = state_sha256({k: v for k, v in teacher.items() if k not in excluded})
    require(state_sha256(model.state_dict()) == retained, "non-projector state changed")
    return model, {"teacher_sha256": expected, "pre_projection_sha256": retained, "fe_gain": gain,
                   "excluded": excluded}


def _teacher(arm, checkpoint, states):
    """Called after G-1. Recheck the archive inventory before torch.load."""
    directory = checkpoint.parent
    require(checkpoint.name == "checkpoint.pt" and checkpoint.is_absolute()
            and not (directory / "STOP").exists(), "unexpected checkpoint or STOP")
    states["phase"] = P.file_identity(directory / "phase_receipt.json")
    phase = Q.read_json(states["phase"]["path"])
    require((phase["arm"], phase["endpoint"], phase["status"], phase["errors"]) == (arm, 19618, "PASSED", []),
            "invalid training parent")
    for key, name in (("checkpoint", "checkpoint.pt"), ("summary", "summary.json"), ("config", "config.json")):
        states[key] = E.pin_file({**phase["files"][name], "path": str(directory / name)})
    summary = Q.read_json(states["summary"]["path"])
    recipe = _recipe(arm)
    require(summary["steps"] == 19618 and summary["stopped"] == "max_steps" and summary["world_size"] == 4
            and summary["contrastive"]["config"] == recipe["contrastive"]
            and summary["contrastive"]["optimizer_updates"] == 19618, "incomplete or wrong archived summary")
    cfg = config_from_dict(recipe)
    require(R.config_to_dict(cfg) == recipe == Q.read_json(states["config"]["path"]), "training recipe differs")
    hist = E.canonical(asdict(R.sanity_config().loader))
    actual = E.canonical(asdict(cfg.loader))
    require(all(actual[k] == hist[k] for k in E.PREPROCESSING), "pose preprocessing differs from training")
    scales = Q.read_json(states["scales"]["path"])["scales"]
    windows = Q.read_json(states["windows"]["path"])["window_s"]
    signature = E.canonical(R.calibration_signature(cfg, states["manifest"]["path"], scales, windows))
    # torch 2.2 mmap requires a string, and the trusted training payload includes RNG objects.
    state = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=False)
    require(state["config"] == recipe and state["step"] == 19618 and state["world_size"] == 4
            and state["ddp_resume_policy"] == "neutral_backward_v1"
            and state["contrastive_state"]["queue"]["last_step"] == 19617, "wrong arm, state or checkpoint dose")
    require(state["data_signature"] == signature and
            state["pose_stats_sha256"] == summary["pose_stats_sha256"] == states["pose_stats"]["sha256"],
            "training inputs or pose statistics differ")
    return _load_ema(cfg, state["teacher"], summary["contrastive"]["final_teacher_sha256"])


class _Meter:
    def __init__(self, model):
        # The key is required by B.PoseProxy/measure_classification. The only
        # model actually in memory is the current stripped 19,618 teacher.
        self.models, self.device, self.records = {"T100-L": model}, "cuda", []

    def measure(self, group, inp, forward):
        before = B.input_identity(inp)
        times = []
        for i in range(8):
            torch.cuda.synchronize()
            start = time.perf_counter()
            value = forward(self.models["T100-L"], inp)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            tensors = value.values() if isinstance(value, dict) else (value[0].local, value[0].z, *value[1:])
            require(all(bool(torch.isfinite(t).all()) for t in tensors), "nonfinite pilot inference")
            require(seconds > 0 and math.isfinite(seconds), "invalid forward duration")
            if i >= 2:
                times.append(seconds)
        require(B.input_identity(inp) == before, "pilot inputs changed")
        self.records.append({"group": group, "input": before, "seconds": times})
        return value


def _projection(task, rows, elapsed_s, wall_s):
    require(wall_s == WALL[task] and 0 <= elapsed_s < math.inf, "wrong extraction walltime or elapsed")
    historical = H.checked_json(BENCH, HISTORICAL["benchmark"])
    groups = ("pose",) if task == "pose" else NAMES[task]
    control = [row for row in historical["records"] if row["group"] in groups]
    require([r["group"] for r in rows] == [r["group"] for r in control], "pilot coverage differs")
    for row, ref in zip(rows, control):
        require(row["input"] == ref["input"], "pilot input differs from historical support")
        require(len(row["seconds"]) == 6 and all(0 < s < math.inf for s in row["seconds"]), "invalid pilot repeats")
    ratios = {}
    for group in groups:
        sample = [s for row in rows if row["group"] == group for s in row["seconds"]]
        ratios[group] = sum(sample) / len(sample) / historical["groups"][group]["control_mean_seconds"]
    # No speedup credit. The point estimate and historical full-job times
    # are the same ones in the published standalone budget for this campaign.
    times = Plan.load_history(E.REPO)["extraction_seconds"][task]
    baseline = max(times["T100-G"], times["T100-LQ"])
    needed = math.ceil(elapsed_s) + math.ceil(1.25 * max(1., *ratios.values()) * baseline) + 180
    return {"task": task, "wall_s": wall_s, "records": rows, "elapsed_s": elapsed_s, "ratios": ratios,
            "historical_control_sha256": HISTORICAL["benchmark"], "historical_wall_s": baseline,
            "warmup": 2, "repeats": 6, "required_s": needed, "passed": needed <= wall_s}


def _pose_config():
    return E.PE.EvalConfig(n_windows=10, window_s=4., seed=20261026, batch=32, device="cuda",
                           loader=R.sanity_config().loader)


def _pilot(task, model, plan, selections):
    meter = _Meter(model)
    if task == "pose":
        data = E.PE.extract(B.PoseProxy(meter), selections["train"][:2],
                            E.PT.PoseStore(plan["paths"]["pose_root"]), _pose_config(), log=lambda _: None)
        require(len(data["meta"]) == 20, "incomplete pose training pilot")
    else:
        loader = B.load_train_p1 if task == "p1" else B.load_train_p2
        for dataset in NAMES[task]:
            w, s, fs, montage, _ = loader(plan, dataset)
            B.measure_classification(meter, dataset, w, s, fs, montage)
    return meter.records


def _sources(task, plan, refs):
    if task != "pose":
        return {}, E.classification_sources(plan, task)
    records, sources = {}, {}
    for split in NAMES["pose"]:
        records[split], inventory = E.pose_sources(plan, split)
        require(len(records[split]) == refs[split]["n_recordings"], "historical recording count differs")
        require(not sources.keys() & inventory.keys(), "shared train/validation source")
        sources.update(inventory)
    return records, sources


def _paths(out, task):
    return {k: out / ("train_subset.npz" if k == "train" else k + ".npz") for k in NAMES[task]}


def _full(model, task, checkpoint, out, plan, selections, code):
    paths = plan["paths"]
    if task == "pose":
        for split, path in _paths(out, task).items():
            data = E.PE.extract(model, selections[split], E.PT.PoseStore(paths["pose_root"]), _pose_config())
            data["config"].update({"checkpoint": str(checkpoint), "which": "teacher", "split": split,
                                   "code_sha": code, "pose_root": paths["pose_root"],
                                   "checkpoint_pose_stats_sha256": plan["inputs"]["pose_stats"]["sha256"]})
            E.PE.save_npz(path, data)
            del data
    else:
        def supplied(path, device, which):
            require((path, device, which) == (str(checkpoint), "cuda", "teacher"), "wrong classification model")
            return model

        args = SimpleNamespace(checkpoint=str(checkpoint), device="cuda", datasets=NAMES[task], batch=64,
                               features=out, splits=Path(plan["inputs"]["splits"]["path"]),
                               root=list(map(Path, paths["roots"])), epn_root=list(map(Path, paths["epn_roots"])),
                               uci_root=Path(paths["uci_root"]))
        # Reuse the exact historical extraction logic. Its legacy load_model
        # cannot load a training-only projector. Supply our verified teacher.
        with patch.object(E.FF, "load_model", supplied):
            if task == "p1":
                C.extract_p1(args, Q.read_json(args.splits), print)
            else:
                C.extract_p2(args, print)


def _details(ref, task, checkpoint, code):
    keys = ("n_windows", "n_users")
    if task == "pose":
        keys += ("split", "n_recordings", "targets")
    else:
        keys += ("dataset", "task", "input_sha256", "splits_sha256", "extraction_recipe", "ordered_rows_sha256",
                 "fold_roles_sha256", "pool_shape", "pool_dtype")
    details = {k: ref[k] for k in keys}
    details["reference_cache_sha256"] = ref["cache_sha256"]
    if task == "pose":
        details["config"] = {**ref["config"], "checkpoint": str(checkpoint), "code_sha": code}
    return details


def _pose_cache(path, expected):
    data = Q.read_targets(path)
    Q.check_selection(data, expected)
    require(Q.target_signature(data) == expected["targets"], "unaligned targets, users, times, masks or stats")
    n, t, j = data["target"].shape
    require((t, j) == (160, 20), "wrong pose geometry")
    real = np.arange(t)[None, :] < data["lengths"][:, None]
    with np.load(path, allow_pickle=False) as z:
        require(int(z["dim"]) == 384 and bool(z["has_head"]) and json.loads(str(z["config_json"])) == expected["config"],
                "pose extraction configuration differs")
        for key, width, dtype in (("lat", 384, "<f2"), ("pred", j, "<f4")):
            x = z[key]
            require(x.shape == (n, t, width) and x.dtype.str == dtype and np.isfinite(x[real]).all(),
                    "wrong pose shape, precision or nonfinite " + key)
            del x


def _class_cache(path, expected, checkpoint, common, splits):
    task, ds = expected["task"], expected["dataset"]
    meta = I.inspect_cache(path)["metadata"]
    identity = {"checkpoint": str(checkpoint), "checkpoint_sha256": common["checkpoint_sha256"],
                "code_sha": common["code_sha"], "encoder_dim": 384, "protocol": C.PROTOCOL,
                "feature_set": C.CR.FEATURE_SET, "calibration_protocol": C.CP.PROTOCOL,
                "task": task, "extraction_recipe": C.recipe(task), "input_sha256": expected["input_sha256"],
                "splits_sha256": splits["sha256"] if task == "p1" else C.CP.P2_SPLITS_SHA256}
    require(all(meta[k] == v for k, v in identity.items()) and all(meta[k] == expected[k] for k in
            ("splits_sha256", "extraction_recipe")), "classification metadata or inputs differ")
    with np.load(path, allow_pickle=False) as z:
        y, s, subjects = (z[k] for k in ("y", "s", "subjects"))
        for k, v in (("y", y), ("s", s), ("subjects", subjects)):
            I._labels(v, k)
        require(len(y) == len(s) == expected["n_windows"] and s.dtype.kind in "US" and subjects.dtype.kind in "US"
                and sorted(set(s.tolist())) == subjects.tolist() and len(subjects) == expected["n_users"],
                "classification subject coverage differs")
        if task == "p1":
            selection = C.CP.pretraining_subjects(Q.read_json(splits["path"]), ds)
        else:
            I._labels(z["all_subjects"], "all_subjects")
            selection = C.CP.p2_internal_subjects(z["all_subjects"].tolist())
        require(selection == subjects.tolist(), "held-out test subjects or wrong selection")
        roles = C.CP.fold_roles(subjects.tolist())
        I.validate_roles(roles, subjects)
        require(E.fingerprint(np.arange(len(y), dtype=np.int64), y, s) == expected["ordered_rows_sha256"]
                and E.fingerprint(roles) == expected["fold_roles_sha256"], "classification rows or folds differ")
        x = z["x_pool"]
        require(list(x.shape) == [len(y), 768] == expected["pool_shape"]
                and x.dtype.str == "<f4" == expected["pool_dtype"] and np.isfinite(x).all(),
                "invalid classification pool")


def _identity(arm, task, checkpoint_sha256, code):
    require(task in NAMES and Q._digest(checkpoint_sha256, 64) and Q._digest(code, 40), "wrong extraction pins")
    return {"protocol": Plan.CAMPAIGN, "task": task, "arm": arm, "which": "teacher", "step": 19618,
            "checkpoint_step": 19618, "checkpoint_sha256": checkpoint_sha256, "code_sha": code,
            "plan_sha256": PLAN_SHA, "postload_recipe_passed": True, "pre_projection": True,
            "model_config": _recipe(arm)["model"], "stats_sha256": _plan()["inputs"]["pose_stats"]["sha256"]}


def _pin(path):
    identity = P.file_identity(path)
    return {"path": str(path), "sha256": identity["sha256"], "bytes": identity["bytes"]}


def _output(path, cache):
    pp = Path(str(path) + ".provenance.json")
    return {**cache, "provenance_path": str(pp), "provenance_sha256": R.sha256_file(pp)}


def _provenance(cache, common, details):
    return {**common, **details, "cache": cache["path"], "cache_sha256": cache["sha256"], "cache_bytes": cache["bytes"]}


def extract(arm, task, checkpoint, out, wall_s):
    started = time.perf_counter()
    checkpoint, out = Path(checkpoint), Path(out)
    require(arm in Plan.ARMS and task in WALL and WALL[task] == wall_s, "unregistered job")
    require(out.is_absolute() and not out.exists() and not out.is_symlink() and out.resolve() == out
            and out.is_relative_to(Path(os.environ["SCRATCH"]).resolve()), "new exclusive SCRATCH output required")
    code = P.code_identity(os.environ["EXPECTED_SHA"])
    require(code == os.environ["WEARUSFM_CODE_SHA"], "inconsistent deploy SHA")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "need one bf16-capable GPU")
    out.mkdir(parents=True, exist_ok=False)
    plan, refs, states = _plan(), _references(task), check_inputs(task)
    model, guard = _teacher(arm, checkpoint, states)
    common = _identity(arm, task, states["checkpoint"]["sha256"], code)
    selections, sources = _sources(task, plan, refs)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    model.to("cuda")
    rows = _pilot(task, model, plan, selections)
    benchmark = _projection(task, rows, time.perf_counter() - started, wall_s)
    P.write_json(out / "benchmark.json", benchmark)
    require(benchmark["passed"], "projected runtime exceeds job walltime")
    _full(model, task, checkpoint, out, plan, selections, code)
    require((selections, sources) == _sources(task, plan, refs), "raw source inventory changed")
    require(not model.training and not any(p.requires_grad for p in model.parameters())
            and state_sha256(model.state_dict()) == guard["pre_projection_sha256"], "frozen teacher changed")
    outputs = {}
    for key, path in _paths(out, task).items():
        cache = _pin(path)
        details = _details(refs[key], task, checkpoint, code)
        if task == "pose":
            _pose_cache(path, details)
        else:
            _class_cache(path, details, checkpoint, common, states["splits"])
        require(_pin(path) == cache, "cache changed during validation")
        P.write_json(str(path) + ".provenance.json", _provenance(cache, common, details))
        outputs[key] = _output(path, cache)
    P.check_unchanged(states)
    require(P.code_identity(code) == code and not (checkpoint.parent / "STOP").exists(), "code or STOP changed")
    runtime = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "numpy": np.__version__,
               "cuda": torch.version.cuda, "torch_threads": torch.get_num_threads(),
               "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}
    P.write_json(out / "receipt.json", {**common, "complete": True, "checkpoint_unchanged": True, "outputs": outputs,
                 "checkpoint_guard": guard, "source_states": states, "benchmark": benchmark, "runtime": runtime,
                 "raw_inputs": {"count": len(sources), "stat_sha256": state_sha256(sources), "unchanged": True},
                 "elapsed_seconds": time.perf_counter() - started})
    return outputs


def validate_receipt(out, arm, task, checkpoint_sha256, code_sha):
    """Authenticate caches locally. No historical or training checkpoint reads."""
    out = Path(out)
    expected = _identity(arm, task, checkpoint_sha256, code_sha)
    report = Q.read_json(out / "receipt.json")
    require(all(report.get(k) == v for k, v in expected.items()) and report["complete"] is True
            and report["checkpoint_unchanged"] is True and report["raw_inputs"]["unchanged"] is True
            and report["raw_inputs"]["count"] > 0, "missing or mismatched extraction receipt")
    guard = report["checkpoint_guard"]
    require(guard["excluded"] == PROJECTOR and Q._digest(guard["teacher_sha256"], 64)
            and Q._digest(guard["pre_projection_sha256"], 64) and 0 < guard["fe_gain"] < math.inf,
            "invalid teacher fingerprint")
    sources = report["source_states"]
    checkpoint = sources["checkpoint"]
    require(checkpoint["sha256"] == checkpoint_sha256 and all(sources[k]["sha256"] == pin["sha256"]
            for k, pin in _plan()["inputs"].items()), "invalid training input pins")
    runtime = report["runtime"]
    require(runtime["matmul_allow_tf32"] is False and runtime["cudnn_allow_tf32"] is True
            and runtime["torch_threads"] == 1, "wrong extraction numeric runtime")
    pilot = report["benchmark"]
    require(pilot["passed"] is True and pilot == Q.read_json(out / "benchmark.json")
            == _projection(task, pilot["records"], pilot["elapsed_s"], WALL[task]), "unverified pilot")
    paths, refs = _paths(out, task), _references(task)
    require(set(report["outputs"]) == set(paths) and set(out.glob("*.npz")) == set(paths.values()),
            "unexpected extraction output set")
    for key, path in paths.items():
        pp = Path(str(path) + ".provenance.json")
        require(not path.is_symlink() and not pp.is_symlink(), "linked cache or provenance")
        cache = _pin(path)
        details = _details(refs[key], task, checkpoint["path"], code_sha)
        require(report["outputs"][key] == _output(path, cache)
                and Q.read_json(pp) == _provenance(cache, expected, details), "cache or provenance changed")
    return report["outputs"]
