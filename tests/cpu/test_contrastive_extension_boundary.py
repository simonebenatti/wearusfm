"""Verify the second and third contrastive restarts against an uninterrupted WSD run."""

import json
import shutil
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_contrastive_runtime import _config, _same_nested
from test_contrastive_training_layout import BENCHMARK, _receipts
from test_contrastive_training_warmup import ARMS, SCIENTIFIC_CHECKPOINT, _train_counting_backwards
from test_pose_training import _pose_setup
from wearusfm.training import ddp_layout, ddp_resume, run
from wearusfm.training.pairing import state_sha256


OLD = {"source_sha256": ddp_resume.TRAINING_19618_SOURCE, "calibration_sha256": "b" * 64,
       "cohort_sha256": "c" * 64, "input_sha256": {"manifest": "a" * 64}}
NEW = {**OLD, "source_sha256": "d" * 64}


def _production_boundary(previous, target):
    cfg = run.with_wsd(run.small_config(), 49046, warmup_steps=1962, keep_checkpoints=(5000, 19618))
    state = {"step": previous, "data_signature": {"input": 1}, "stream": {"world_size": 4},
             "contrastive_provenance": OLD if previous == 19618 else NEW}
    return state, replace(cfg, max_steps=target)


def test_source_and_wsd_positions_match_original_campaign():
    bridge = BENCHMARK.parent / "training_release_20261203/source_bridge.json"
    assert json.loads(bridge.read_text())["release"]["source_sha256"] == OLD["source_sha256"]
    state, cfg = _production_boundary(19618, 39237)
    assert ddp_resume.extension_reference(state, cfg, NEW, OLD["source_sha256"]) == 5001
    state, cfg = _production_boundary(39237, 49046)
    assert ddp_resume.extension_reference(state, cfg, NEW, NEW["source_sha256"]) == 39237
    assert run._lr_at(39236, cfg) == run._lr_at(39237, cfg) == cfg.lr
    assert run._lr_at(39238, cfg) < cfg.lr
    assert run._lr_at(49045, cfg) == pytest.approx(cfg.lr / 9809)


@pytest.mark.parametrize("previous,target", [(19618, 49046), (19617, 39237), (39237, 49045), (39238, 49046)])
def test_wrong_boundary_is_blocked(previous, target):
    state, cfg = _production_boundary(previous, target)
    with pytest.raises(ValueError, match="extension boundary"):
        ddp_resume.extension_reference(state, cfg, NEW, state["contrastive_provenance"]["source_sha256"])


@pytest.mark.parametrize("field", ["calibration_sha256", "cohort_sha256", "input_sha256", "source_sha256"])
@pytest.mark.parametrize("previous,target", [(19618, 39237), (39237, 49046)])
def test_new_source_never_allows_an_unregistered_parent_or_other_changes(previous, target, field):
    state, cfg = _production_boundary(previous, target)
    prior = {**state["contrastive_provenance"], field: "e" * 64}
    state["contrastive_provenance"] = prior
    with pytest.raises(ValueError, match="checkpoint provenance"):
        ddp_resume.extension_reference(state, cfg, NEW, prior["source_sha256"])


@pytest.mark.parametrize("missing", ["stream", "data_signature"])
def test_extension_requires_full_stream_identity(missing):
    state, cfg = _production_boundary(19618, 39237)
    state.pop(missing)
    with pytest.raises(ValueError, match="stream or data"):
        ddp_resume.extension_reference(state, cfg, NEW, OLD["source_sha256"])


@pytest.mark.parametrize("provenance", [None, OLD, {"source_sha256": "a" * 64}, {**NEW, "source_sha256": "wrong"}])
def test_new_source_and_full_provenance_required(provenance):
    state, cfg = _production_boundary(19618, 39237)
    with pytest.raises(ValueError, match="extension (source|provenance)"):
        ddp_resume.extension_reference(state, cfg, provenance, OLD["source_sha256"])


def test_altered_schedule_is_rejected_even_at_matching_boundary():
    state, cfg = _production_boundary(19618, 39237)
    cfg = replace(cfg, schedule=replace(cfg.schedule, decay_fraction=.15))
    with pytest.raises(ValueError, match="extension schedule"):
        ddp_resume.extension_reference(state, cfg, NEW, OLD["source_sha256"])


@pytest.mark.parametrize("arm", ARMS)
def test_complete_production_layout_chain_and_mismatches(tmp_path, arm):
    _receipts(tmp_path, arm)
    expected = [5000, 5001]
    for update in (19619, 39237, 39238, 49046):
        expected.append(update)
        for rank in range(4):
            receipt = json.loads((tmp_path / f"ddp_layout.step0005001.rank{rank}.json").read_bytes())
            receipt["update"] = update
            path = tmp_path / f"ddp_layout.step{update:07d}.rank{rank}.json"
            path.write_text(json.dumps(receipt))
        if update in (39237, 49046):
            result = ddp_layout.verify_layout(tmp_path, arm, update, benchmark_dir=BENCHMARK / arm)
            assert result["updates"] == expected
    for update in expected:
        path = tmp_path / f"ddp_layout.step{update:07d}.rank2.json"
        original = path.read_bytes()
        receipt = json.loads(original)
        receipt["layout"][0]["members"][0]["name"] += "_wrong"
        receipt["layout_sha256"] = ddp_layout._layout_sha(receipt["layout"])
        path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match=f"Different DDP layout at step {update}, rank 2"):
            ddp_layout.verify_layout(tmp_path, arm, 49046, benchmark_dir=BENCHMARK / arm)
        path.write_bytes(original)


def _train_stages(rank, tmp, root, manifest, pose):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp / "store").as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        ctx = run.DistContext(rank, 4, rank)
        for arm in ARMS:
            base = _config(pose, arm)
            cfg = replace(base, model=replace(base.model, muscle_dropout=.25), max_steps=10, prefetch=True,
                          schedule=replace(base.schedule, total_steps=10, keep_checkpoints=(2, 4)),
                          eval_every=2, alarm=replace(base.alarm, patience=10))
            uninterrupted = tmp / arm / "continuous"
            staged = tmp / arm / "staged"
            full = _train_counting_backwards(cfg, root, manifest, uninterrupted, ctx,
                                              contrastive_resume_warmup=True, contrastive_provenance=NEW)
            assert full == 10
            with patch.object(ddp_resume, "TRAINING_STEPS", (2, 4, 8, 10)):
                for previous, target in ((0, 2), (2, 4), (4, 8), (8, 10)):
                    provenance = OLD if target <= 4 else NEW
                    prior = {8: OLD, 10: NEW}.get(target)
                    if previous == 4 and arm == "CN":
                        with pytest.raises(ValueError, match="only max_steps"):
                            run.train(replace(cfg, max_steps=8, prefetch=False), manifest, [root], staged, dist=ctx,
                                      contrastive_resume_warmup=True, contrastive_provenance=NEW,
                                      contrastive_resume_source_sha256=OLD["source_sha256"])
                    count = _train_counting_backwards(
                        replace(cfg, max_steps=target), root, manifest, staged, ctx, contrastive_resume_warmup=True,
                        contrastive_provenance=provenance,
                        contrastive_resume_source_sha256=prior["source_sha256"] if prior else None,
                    )
                    assert count == target - previous + int(previous > 0)
                    if rank == 0:
                        shutil.copyfile(staged / "summary.json", staged / f"summary.{target}.json")
                        if target in (8, 10):
                            rolling = torch.load(staged / "checkpoint.pt", weights_only=False)
                            named = "checkpoint_predecay.pt" if target == 8 else "checkpoint_postdecay.pt"
                            snapshot = torch.load(staged / named, weights_only=False)
                            assert state_sha256(rolling) == state_sha256(snapshot)
                    dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_further_restarts_reproduce_continuous_wsd_on_four_real_ranks(tmp_path):
    root, manifest, pose = _pose_setup(tmp_path)
    mp.spawn(_train_stages, args=(tmp_path, root, manifest, pose), nprocs=4, join=True)
    for arm in ARMS:
        full = tmp_path / arm / "continuous"
        staged = tmp_path / arm / "staged"
        assert not list(staged.glob("ddp_layout.step0000004.*"))
        for step, filename in ((8, "checkpoint_predecay.pt"), (10, "checkpoint_postdecay.pt")):
            continuous = torch.load(full / filename, weights_only=False)
            resumed = torch.load(staged / filename, weights_only=False)
            assert resumed["step"] == step
            assert resumed["contrastive_provenance"] == NEW
            assert resumed["ddp_resume_policy"] == ddp_resume.POLICY
            for key in SCIENTIFIC_CHECKPOINT:
                _same_nested(continuous[key], resumed[key])
        for previous, target in ((4, 8), (8, 10)):
            summary = json.loads((staged / f"summary.{target}.json").read_text())
            parent = json.loads((staged / f"summary.{previous}.json").read_text())
            assert summary["contrastive_resume_warmup"] == {
                "policy": ddp_resume.POLICY, "checkpoint_step": previous, "applied_before_update": previous + 1,
            }
            for rank in range(4):
                receipt = json.loads((staged / f"ddp_resume_warmup.step{previous + 1:07d}.rank{rank}.json").read_text())
                assert receipt["failure"] is None and receipt["before"] == receipt["after"]
                for model in ("student", "teacher"):
                    assert receipt["before"][model] == parent["contrastive"][f"final_{model}_sha256"]
                reference = json.loads((staged / f"ddp_layout.step0000003.rank{rank}.json").read_text())
                for update in (previous + 1, target):
                    layout = json.loads((staged / f"ddp_layout.step{update:07d}.rank{rank}.json").read_text())
                    assert layout["phase"] == "resume" and layout["layout"] == reference["layout"]
