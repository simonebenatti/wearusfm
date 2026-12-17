"""Contract of the internal 4-rank driver, without GPU allocation or cluster access."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import backbone_delta_train as driver


@pytest.mark.parametrize("phase, step", [("bench-start", 544), ("bench-resume", 576),
                                         ("train-start", 19618), ("train-resume", 49046)])
def test_frozen_recipe_changes_only_stop_and_benchmark_copy(phase, step):
    cfg = driver.phase_config(phase)
    driver.R._check_wsd(cfg)
    path = driver.ROOT / "results/infra/backbone_delta_20261217/config_49046.json"
    expected = json.loads(path.read_bytes())
    assert driver.R.sha256_file(path) == driver.RECIPE_SHA
    expected["max_steps"] = step
    if phase.startswith("bench"):
        expected["schedule"]["keep_checkpoints"].insert(0, 544)
    assert driver.R.config_to_dict(cfg) == expected


def test_authenticated_historical_inputs(monkeypatch, tmp_path):
    job = driver.input_job()
    assert set(job["inputs"]) == {"manifest", "window_seconds", "scales", "pose_stats"}
    assert job["cohort"]["sha256"] == driver.R.sha256_file(driver.ROOT / job["cohort"]["path"])
    assert len(driver.source_sha256()) == 64
    monkeypatch.setattr(driver, "HISTORICAL", tmp_path)
    (tmp_path / "benchmark_C0.job.json").write_text(json.dumps({**job, "roots": []}))
    with pytest.raises(ValueError, match="input binding"):
        driver.input_job()


@pytest.mark.parametrize("series", ["bench", "train"])
def test_continuation_checks_all_ranks_and_exact_parent_bytes(monkeypatch, tmp_path, series):
    monkeypatch.setattr(driver, "RUNS", tmp_path)
    out = tmp_path / series
    start, resume = f"{series}-start", f"{series}-resume"
    cfg = driver.phase_config(start)
    driver.R._check_resume_recipe(driver.phase_config(resume), {"config": driver.R.config_to_dict(cfg)})
    init, prov = {"delta_initial_sha256": "a" * 64}, {"deploy_sha": "b" * 40}
    driver.prepare_output(out, start, init, prov)
    with pytest.raises(FileExistsError):
        driver.prepare_output(out, start, init, prov)
    with pytest.raises(ValueError, match="path"):
        driver.prepare_output(tmp_path / "other", start, init, prov)
    path = out / "checkpoint.pt"
    torch.save({"step": cfg.max_steps, "config": driver.R.config_to_dict(cfg)}, path)
    for rank in range(4):
        row = dict(status="PASSED", phase=start, steps=cfg.max_steps, rank=rank, world_size=4,
                   config_sha256=driver.config_sha256(cfg), provenance=prov, initial=init)
        if rank == 0:
            row["checkpoint_sha256"] = driver.R.sha256_file(path)
        (out / f"delta.{start}.rank{rank}.json").write_text(json.dumps(row))
    driver.prepare_output(out, resume, init, prov)
    with pytest.raises(ValueError, match="receipt"):
        driver.prepare_output(out, resume, init, {"deploy_sha": "c" * 40})
    last = out / f"delta.{start}.rank3.json"
    last.write_text(json.dumps({**row, "status": "FAILED"}))
    with pytest.raises(ValueError, match="receipt"):
        driver.prepare_output(out, resume, init, prov)
    last.write_text(json.dumps(row))
    path.write_bytes(b"unexpected checkpoint")
    with pytest.raises(ValueError, match="changed parent"):
        driver.prepare_output(out, resume, init, prov)


def test_changes_use_only_four_supported_patches_without_crossing_samples():
    # First sample changes at 4, so endpoints 4,5,6 change. Second loses all channels at 4.
    vis = torch.ones(3, 10, dtype=torch.bool)
    vis[0, 4:] = False
    vis[2, 4] = False
    valid = torch.stack([vis[:2].any(0), vis[2]])
    delta = torch.zeros(2, 10, 2, 3)
    delta[0, 4:7] = 3
    delta[1, 4:8] = 999
    result = driver.channel_statistics(vis, valid, [2, 1], delta, torch.ones_like(delta))
    assert result["changed"] == {"n": 3, "delta_mse": 9., "full_mse": 1., "difference_mse": 4.}
    assert result["stable"] == {"n": 7, "delta_mse": 0., "full_mse": 1., "difference_mse": 1.}
    empty = driver.channel_statistics(vis, torch.zeros_like(valid), [2, 1], delta, delta)
    assert empty["changed"]["n"] == 0 and empty["stable"]["delta_mse"] is None


def test_train_call_pins_new_initial_hash_without_historical_extension(monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "RUNS", tmp_path)
    provenance = {"deploy_sha": "a" * 40}
    monkeypatch.setattr(driver, "checked_inputs", lambda cfg: ("manifest", [], {}, {}, provenance))
    initial = {"matches_leonardo_initial": True, "trainable_tensors": [270, 272],
               "delta_initial_sha256": "f" * 64}
    monkeypatch.setattr(driver.check, "check", lambda: initial)
    monkeypatch.setattr(driver, "numeric_profile", lambda require_cuda: nullcontext({"cuda": require_cuda}))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    ctx = driver.R.DistContext(0, 4, 0)
    args = argparse.Namespace(phase="train-start", out_dir=tmp_path / "train", time_limit_s=60)

    def train(cfg, manifest, roots, out, **kw):
        assert kw["expected_contrastive_initial_sha256"] == initial["delta_initial_sha256"]
        assert kw["contrastive_provenance"] == provenance
        assert kw["contrastive_resume_warmup"] is True
        assert kw.get("contrastive_resume_source_sha256") is None
        assert kw["num_workers"] == 6 and kw["dist"] == ctx
        (out / "checkpoint.pt").write_bytes(b"saved")
        return {"stopped": "max_steps", "steps": cfg.max_steps}

    monkeypatch.setattr(driver.R, "train", train)
    initial["matches_leonardo_initial"] = False
    with pytest.raises(ValueError, match="production C0"):
        driver.execute(args, ctx)
    assert not args.out_dir.exists()
    initial["matches_leonardo_initial"] = True
    monkeypatch.setenv("DELTA_INITIAL_SHA256", "0" * 64)
    for phase in ("train-start", "train-resume"):
        with pytest.raises(ValueError, match="accepted benchmark"):
            driver.execute(argparse.Namespace(**{**vars(args), "phase": phase}), ctx)
    assert not args.out_dir.exists()
    monkeypatch.setenv("DELTA_INITIAL_SHA256", initial["delta_initial_sha256"])
    driver.execute(args, ctx)
    row = json.loads((args.out_dir / "delta.train-start.rank0.json").read_bytes())
    assert (row["status"], row["steps"], row["initial"]) == ("PASSED", 19618, initial)
    assert row["checkpoint_sha256"] == driver.R.sha256_file(args.out_dir / "checkpoint.pt")
    args.phase, args.out_dir = "bench-start", tmp_path / "bench"
    monkeypatch.setattr(driver.R, "train", lambda *a, **kw: {"steps": 544, "stopped": "time_limit"})
    with pytest.raises(RuntimeError, match="incomplete phase"):
        driver.execute(args, ctx)
    assert not list(args.out_dir.glob("delta.*"))
