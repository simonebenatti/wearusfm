"""Read the native DDP reducer layout at a completed backward, before AdamW."""
import hashlib
import json
from pathlib import Path
import socket

import torch
import torch.distributed as dist


SCHEMA = "contrastive-native-ddp-layout-v1"
# The four historical CN and CR DDP logs are pairwise byte-identical by rank.
HISTORICAL_RANK_SHA256 = (
    "8fcb1cf5badf8024c28118ae03a09739bc1210a1230b32e7491b2b531006efb2",
    "2380ab94287f7ccac6400809afa4873c8ba012de76efc1aff6a5b7f8ecc22b48",
    "e196d023e21049fe64e4bcf8285d4fc3ae30e44f045d12330cba67d011be7172",
    "4ad9aeb7b2b917f4d5c347748015c1347929f90dc790c626d31ccd317cfdad50",
)


def _layout_sha(layout):
    return hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _path(folder, update, rank):
    return folder / f"ddp_layout.step{update:07d}.rank{rank}.json"


def bucket_layout(buckets, student):
    parameters = {id(p): (i, name) for i, (name, p) in enumerate(
        (name, p) for name, p in student.named_parameters() if p.requires_grad)}
    layout = []
    seen = []
    for bucket in buckets:
        buf = bucket.buffer()
        members = []
        for param, view in zip(bucket.parameters(), bucket.gradients(), strict=True):
            pid, name = parameters[id(param)]
            offset = view.storage_offset() - buf.storage_offset()
            if view.shape != param.shape or view.dtype != param.dtype or view.dtype != buf.dtype:
                raise ValueError(f"Native DDP layout tensor mismatch at {name}")
            members.append({"id": pid, "name": name, "offset": offset, "numel": param.numel()})
            seen.append(pid)
        if bucket.index() != len(layout) or not members:
            raise ValueError("Invalid native DDP bucket index or empty bucket")
        layout.append({"index": bucket.index(), "dtype": str(buf.dtype),
                       "bytes": buf.numel() * buf.element_size(), "members": members})
    if sorted(seen) != list(range(len(parameters))) or not layout:
        raise ValueError("Missing or repeated native DDP parameters")
    return layout


def _load(folder, arm, update, rank, world, phase):
    path = _path(folder, update, rank)
    if path.is_symlink():
        raise ValueError(f"Linked DDP receipt {path}")
    rec = json.loads(path.read_bytes())
    if ((rec["schema"], rec["arm"], rec["phase"], rec["update"], rec["rank"], rec["world_size"])
            != (SCHEMA, arm, phase, update, rank, world) or rec["layout_sha256"] != _layout_sha(rec["layout"])):
        raise ValueError(f"Unexpected DDP layout identity at {path}")
    return rec


def record_layout(ddp, student, ctx, folder, arm, update, restart_step, *, extension_reference=None):
    """DDP's join implementation uses this same native view to enumerate reductions.

    The C++ reducer returns GradBuckets in reduction order, with the actual
    member parameters and views of zero buffers. No hook or alternate
    collective participates in any model backward. Sample before next forward
    because that forward can rebuild the reducer.
    """
    error, signature = None, None
    try:
        layout = bucket_layout(ddp.reducer._get_zeros_like_grad_buckets(), student)
        signature = _layout_sha(layout)
        rec = {"schema": SCHEMA, "arm": arm, "rank": ctx.rank, "world_size": ctx.world_size, "update": update,
               "phase": "initial" if restart_step is None else "resume", "host": socket.gethostname(),
               "device": str(next(student.parameters()).device), "layout_sha256": signature, "layout": layout}
        with _path(folder, update, ctx.rank).open("x") as stream:
            json.dump(rec, stream, indent=2)
            stream.write("\n")
        if restart_step is not None:
            reference = (_load(folder, arm, restart_step, ctx.rank, ctx.world_size, "initial")
                         if extension_reference is None else
                         _load(folder, arm, extension_reference, ctx.rank, ctx.world_size, "resume"))
            if reference["layout"] != layout:
                raise ValueError(f"DDP reduction layout at {update} differs from step {reference['update']}")
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        error = str(exc)
    observations = [None] * ctx.world_size
    dist.all_gather_object(observations, (signature, error), group=ddp.process_group)
    for rank, (_, reason) in enumerate(observations):
        if reason is not None:
            return f"rank {rank}: {reason}"
    if len({s for s, _ in observations}) != 1:
        return "Native DDP reduction layout differs between ranks"
    return None


def _check_production_layout(layout):
    ids, names = [], []
    for index, bucket in enumerate(layout):
        if bucket["index"] != index or not bucket["members"] or bucket["dtype"] not in ("torch.float32", "torch.float64"):
            raise ValueError("Invalid production bucket index, dtype or members")
        width = 8 if bucket["dtype"] == "torch.float64" else 4
        end = 0
        for row in bucket["members"]:
            if (type(row["offset"]) is not int or row["offset"] < end or type(row["numel"]) is not int
                    or row["numel"] <= 0 or not isinstance(row["name"], str) or not row["name"]):
                raise ValueError("Invalid or overlapping production DDP parameter")
            end = row["offset"] + row["numel"]
            ids.append(row["id"])
            names.append(row["name"])
        if end * width > bucket["bytes"]:
            raise ValueError("Production DDP member outside bucket")
    if sorted(ids) != list(range(270)) or len(set(names)) != 270:
        raise ValueError("Incomplete production DDP inventory")


def verify_layout(out_dir, arm, endpoint, *, benchmark_dir):
    """O-A. Verify all ranks and phases up to the endpoint, and historical CN/CR groupings."""
    from wearusfm.training.ddp_resume import TRAINING_STEPS

    if endpoint not in TRAINING_STEPS or arm not in ("C0", "CN", "CR"):
        raise ValueError("Unexpected arm or endpoint for native DDP comparison")
    out_dir = Path(out_dir)
    initial, base, predecay, final = TRAINING_STEPS
    updates = [initial]
    if endpoint >= base:
        updates.append(initial + 1)
    if endpoint >= predecay:
        updates.extend([base + 1, predecay])
    if endpoint == final:
        updates.extend([predecay + 1, final])
    reference = None
    for update in updates:
        for rank in range(4):
            rec = _load(out_dir, arm, update, rank, 4, "initial" if update == initial else "resume")
            if reference is None:
                reference = rec["layout"]
                _check_production_layout(reference)
            if reference != rec["layout"]:
                raise ValueError(f"Different DDP layout at step {update}, rank {rank}")
    if arm != "C0":
        ids = [[p["id"] for p in bucket["members"]] for bucket in reference]
        sizes = [bucket["bytes"] for bucket in reference]
        for rank, sha in enumerate(HISTORICAL_RANK_SHA256):
            data = (Path(benchmark_dir) / f"trace-{rank}.ddp.jsonl").read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Changed historical DDP reference for {arm} rank {rank}")
            # The pinned 545..576 continuous trace has one stable rebuilt layout.
            historical = json.loads(data.splitlines()[0])
            ordered = [[int(pid) for pid in bucket.split()]
                       for bucket in historical["rebuilt_per_bucket_param_indices"].split(",")]
            if ids != ordered or sizes != [int(n) for n in historical["rebuilt_bucket_sizes"].split(",")]:
                raise ValueError(f"Production DDP layout differs from {arm} continuous benchmark")
    return {"status": "PASSED", "updates": updates, "ranks": 4, "parameters": 270, "buckets": len(reference),
            "layout_sha256": _layout_sha(reference), "historical_layout": "not_recorded" if arm == "C0" else "matched"}
