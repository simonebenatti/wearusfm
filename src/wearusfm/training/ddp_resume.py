"""Prepare the live DDP reducer on the first staged update of a contrastive restart."""

import copy
import json
import random

import numpy as np
import torch

from wearusfm.training.pairing import state_sha256


POLICY = "neutral_backward_v1"


def _rng(device):
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "rng_torch_cpu": torch.get_rng_state(),
        "rng_torch_device": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
    }


def _boundary(student, teacher, opt, runtime, micros, input_digest, rng):
    # state_dict includes the queue and coverage, but omits IDs and scratch prepared for this batch.
    serialized = runtime.state_dict()
    transient = {key: value for key, value in vars(runtime).items()
                 if key not in {"cfg", "queue", "expected_datasets", "coverage", "coverage_reports"}}
    components = {
        "student": student.state_dict(), "teacher": teacher.state_dict(), "optimizer": opt.state_dict(),
        "contrastive_state": serialized, "prepared_runtime_sha256": transient,
        "student_buffers_sha256": dict(student.named_buffers()), "teacher_buffers_sha256": dict(teacher.named_buffers()),
        "anchor_targets_sha256": [m.anchor_targets for m in micros], **rng,
    }
    return {**{k: state_sha256(v) for k, v in components.items()}, "input_sha256": input_digest(micros),
            "grad_none": all(p.grad is None for m in (student, teacher) for p in m.parameters())}


def prepare_reducer(backward, student, teacher, opt, runtime, micros, input_digest, device, ctx, out_dir):
    """Run one true backward, discard its gradients, and verify the boundary on every rank."""
    rng = _rng(device)
    before = _boundary(student, teacher, opt, runtime, micros, input_digest, rng)
    buffers = [(value, value.detach().clone()) for module in (student, teacher) for value in module.buffers()]
    # attach() stages keys and coverage even for C0. The real update must see precisely the prepared runtime.
    isolated = copy.deepcopy(runtime)
    try:
        backward_failure, _ = backward(isolated)
    finally:
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for dest, saved in buffers:
                if not torch.equal(dest, saved):
                    dest.copy_(saved)
        random.setstate(rng["python_rng"])
        np.random.set_state(rng["numpy_rng"])
        torch.set_rng_state(rng["rng_torch_cpu"])
        if rng["rng_torch_device"] is not None:
            torch.cuda.set_rng_state(rng["rng_torch_device"], device)

    update = runtime.step + 1
    after = _boundary(student, teacher, opt, runtime, micros, input_digest, _rng(device))
    boundary_failure = ("neutral DDP backward changed the scientific boundary"
                        if not before["grad_none"] or before != after else None)
    failures = [reason for reason in (backward_failure, boundary_failure) if reason is not None]
    failure = " | ".join(failures) or None
    receipt = {"schema": POLICY, "arm": runtime.cfg.arm, "world_size": ctx.world_size, "rank": ctx.rank,
               "update": update, "before": before, "after": after, "failure": failure,
               "backward_failure": backward_failure, "boundary_failure": boundary_failure}
    try:
        with (out_dir / f"ddp_resume_warmup.step{update:07d}.rank{ctx.rank}.json").open("x") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
    except OSError as exc:
        failure = " | ".join([*failures, f"neutral DDP backward receipt: {exc}"])
    # A bad boundary or an unwritable receipt on a single rank must stop all ranks before the real forward.
    errors = [None] * ctx.world_size
    torch.distributed.all_gather_object(errors, failure)
    return next((f"rank {i}: {reason}" for i, reason in enumerate(errors) if reason is not None), None)
