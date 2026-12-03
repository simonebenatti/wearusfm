"""Exercise the production restart policy with the real three-arm trainer on four CPU ranks."""

import json
import shutil
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_contrastive_runtime import _config, _same_nested
from test_pose_training import _pose_setup
from wearusfm.training import run as trainer
from wearusfm.training.ddp_layout import bucket_layout


ARMS = ("C0", "CN", "CR")
SCIENTIFIC_CHECKPOINT = (
    "student", "teacher", "optimizer", "step", "alarm_counts", "stream", "data_signature",
    "contrastive_state", "contrastive_initial_sha256", "contrastive_provenance",
    "world_size", "rank_rng", "torch_rng", "pose_stats_sha256",
)


def _read(path):
    return json.loads(path.read_text())


def _train_counting_backwards(cfg, root, manifest, output, ctx, **kwargs):
    # Hook a base-loss parameter which participates on every step, in all three arms.
    # No communication hook or replacement of the training/backward function.
    backward_calls = []
    wrap = trainer._ddp_wrap

    def observe(student, *args):
        ddp = wrap(student, *args)
        student.anchor_heads.rms.bias.register_hook(lambda grad: backward_calls.append(None))
        return ddp

    with patch.object(trainer, "_ddp_wrap", observe):
        summary = trainer.train(cfg, manifest, [root], output, device="cpu", dist=ctx, log=lambda _: None, **kwargs)
    assert summary["stopped"] == "max_steps" and summary["steps"] == cfg.max_steps
    return len(backward_calls)


def _check_native_order_with_real_hook(rank):
    """Compare the snapshot with the actual Gloo hook before and after the first rebuild."""
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)
            self.scale = torch.nn.Parameter(torch.ones(8, dtype=torch.float64))

        def forward(self, x):
            return (self.linear(x).double() * self.scale).sum()

    model = Mixed()
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.0001)
    identities = {id(p): (i, n) for i, (n, p) in enumerate(model.named_parameters())}
    actual = []
    def hook(state, bucket):
        flat = bucket.buffer()
        members = []
        for param, view in zip(bucket.parameters(), bucket.gradients(), strict=True):
            pid, name = identities[id(param)]
            members.append({"id": pid, "name": name, "offset": view.storage_offset() - flat.storage_offset(),
                            "numel": param.numel()})
        actual.append({"index": bucket.index(), "dtype": str(flat.dtype),
                       "bytes": flat.numel() * flat.element_size(), "members": members})
        return allreduce_hook(ddp.process_group, bucket)
    ddp.register_comm_hook(None, hook)
    collected = []
    for _ in range(3):
        actual.clear()
        ddp.zero_grad(set_to_none=True)
        ddp(torch.full((2, 8), 0.125 * (rank + 1))).backward()
        observed = bucket_layout(ddp.reducer._get_zeros_like_grad_buckets(), model)
        assert observed == actual
        assert {b["dtype"] for b in observed} == {"torch.float32", "torch.float64"}
        collected.append(observed)
    assert collected[0] != collected[1] and collected[1] == collected[2]


def _train_pairs(rank, tmp, root, manifest, pose, prefetch):
    world = 4
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp / "store").as_uri(), rank=rank, world_size=world,
                            timeout=timedelta(seconds=90))
    try:
        if not prefetch:
            _check_native_order_with_real_hook(rank)
        ctx = trainer.DistContext(rank, world, rank)
        for arm in ARMS:
            cfg = _config(pose, arm)
            cfg = replace(cfg, prefetch=prefetch, model=replace(cfg.model, muscle_dropout=.25),
                          schedule=replace(cfg.schedule, keep_checkpoints=(2, 3)))
            full = tmp / arm / "continuous"
            split = tmp / arm / "resumed"
            assert _train_counting_backwards(cfg, root, manifest, full, ctx, contrastive_resume_warmup=True) == 4
            if rank == 0:
                split.mkdir()
                shutil.copyfile(full / "checkpoint_step0000002.pt", split / "checkpoint.pt")
                for path in full.glob("ddp_layout.step0000002.rank*.json"):
                    shutil.copyfile(path, split / path.name)
            dist.barrier()
            # Two real updates remain. Exactly one extra backward may occur.
            assert _train_counting_backwards(cfg, root, manifest, split, ctx, contrastive_resume_warmup=True) == 3
            if arm == "CN":
                blocked = tmp / arm / "blocked"
                if rank == 0:
                    blocked.mkdir()
                    shutil.copyfile(full / "checkpoint_step0000002.pt", blocked / "checkpoint.pt")
                    (blocked / "ddp_resume_warmup.step0000003.rank2.json").write_text("existing receipt")
                dist.barrier()
                summary = trainer.train(cfg, manifest, [root], blocked, device="cpu", dist=ctx,
                                        log=lambda _: None, contrastive_resume_warmup=True)
                assert summary["steps"] == 2 and "rank 2" in summary["stopped"]
    finally:
        dist.destroy_process_group()


def _metrics(folder):
    return [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("prefetch", [False, True])
def test_real_ddp_resumes_all_three_arms_without_mutating_the_training_trajectory(tmp_path, prefetch):
    root, manifest, pose = _pose_setup(tmp_path)
    mp.spawn(_train_pairs, args=(tmp_path, root, manifest, pose, prefetch), nprocs=4, join=True)
    for arm in ARMS:
        full = tmp_path / arm / "continuous"
        split = tmp_path / arm / "resumed"
        assert not list(full.glob("ddp_resume_warmup.*.json"))
        fresh_policy = _read(full / "summary.json")["contrastive_resume_warmup"]
        assert fresh_policy == {"policy": "neutral_backward_v1", "checkpoint_step": None, "applied_before_update": None}
        assert _read(split / "summary.json")["contrastive_resume_warmup"] == {
            "policy": "neutral_backward_v1", "checkpoint_step": 2, "applied_before_update": 3,
        }
        receipts = sorted(split.glob("ddp_resume_warmup.*.json"))
        assert [p.name for p in receipts] == [f"ddp_resume_warmup.step0000003.rank{r}.json" for r in range(4)]
        for rank, path in enumerate(receipts):
            receipt = _read(path)
            assert (receipt["rank"], receipt["world_size"], receipt["update"]) == (rank, 4, 3)
            assert receipt["before"] == receipt["after"]
            assert receipt["failure"] is receipt["backward_failure"] is receipt["boundary_failure"] is None
            before = _read(full / f"ddp_layout.step0000002.rank{rank}.json")
            first = _read(split / f"ddp_layout.step0000003.rank{rank}.json")
            assert before["phase"] == "initial" and first["phase"] == "resume"
            assert before["layout"] == first["layout"] and before["layout_sha256"] == first["layout_sha256"]
        # Compare both the first real optimizer update and the following update.
        for filename in ("checkpoint_step0000003.pt", "checkpoint.pt"):
            continuous = torch.load(full / filename, weights_only=False)
            resumed = torch.load(split / filename, weights_only=False)
            for key in SCIENTIFIC_CHECKPOINT:
                _same_nested(continuous[key], resumed[key])
        metrics = _metrics(split)
        assert [r["step"] for r in metrics] == [3, 4]
        for row, reference in zip(metrics, _metrics(full)[-2:], strict=True):
            for key in ("windows", "total", "grad_norm", "pose", "contrast_nce", "contrast_rnc",
                        "contrast_nce_weight", "contrast_rnc_weight", "contrast_projector_grad_norm"):
                assert row[key] == reference[key], (arm, row["step"], key)
        # All three schedules actually evaluate both terms. CN trains its projection.
        assert any(r["contrast_nce_eligible"] > 0 for r in metrics)
        assert any(r["contrast_rnc_windows"] > 0 for r in metrics)
        if arm == "CN":
            assert any(r["contrast_projector_grad_norm"] > 0 for r in metrics)
            blocked = tmp_path / arm / "blocked"
            assert (blocked / "ddp_resume_warmup.step0000003.rank2.json").read_text() == "existing receipt"
            assert (blocked / "checkpoint.pt").read_bytes() == (full / "checkpoint_step0000002.pt").read_bytes()
            assert _metrics(blocked) == []
