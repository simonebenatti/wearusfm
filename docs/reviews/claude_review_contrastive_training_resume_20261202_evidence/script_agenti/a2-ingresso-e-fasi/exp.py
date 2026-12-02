"""Flag-off equivalence base vs candidate, and cross cases of the resume policy marker (CPU only)."""
import json
import shutil
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

SRC, DATA, OUT, MODE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
CLONE_TESTS = Path(sys.argv[5])
sys.path.insert(0, str(CLONE_TESTS))
sys.path.insert(0, str(SRC / "src"))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from wearusfm.training import run as R  # noqa: E402
from test_pose_training import _pose_setup, _r3_config  # noqa: E402
from test_contrastive_runtime import _config  # noqa: E402

assert str(Path(R.__file__).resolve()).startswith(str(SRC.resolve())), R.__file__


def paths():
    meta = json.loads((DATA / "meta.json").read_text())
    return Path(meta["root"]), Path(meta["manifest"]), Path(meta["pose"])


def single():
    root, manifest, pose = paths()
    torch.set_num_threads(1)
    for arm in ("CN", "C0"):
        cfg = _config(pose, arm)
        cfg = replace(cfg, schedule=replace(cfg.schedule, keep_checkpoints=(2,)))
        full, split = OUT / f"single_{arm}" / "full", OUT / f"single_{arm}" / "split"
        R.train(cfg, manifest, [root], full, log=lambda _: None)
        split.mkdir(parents=True)
        shutil.copyfile(full / "checkpoint_step0000002.pt", split / "checkpoint.pt")
        R.train(cfg, manifest, [root], split, log=lambda _: None)
    cfg = _r3_config(pose)
    full, split = OUT / "single_pose" / "full", OUT / "single_pose" / "split"
    R.train(cfg, manifest, [root], full, log=lambda _: None)
    split.mkdir(parents=True)
    shutil.copyfile(full / "checkpoint_step0000003.pt", split / "checkpoint.pt")
    R.train(cfg, manifest, [root], split, log=lambda _: None)


def _ddp(rank, world, store, flag_runs):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store.as_uri(), rank=rank, world_size=world, timeout=timedelta(seconds=120))
    try:
        root, manifest, pose = paths()
        ctx = R.DistContext(rank, world, rank)
        for arm in ("CN", "CR"):
            cfg = _config(pose, arm)
            cfg = replace(cfg, schedule=replace(cfg.schedule, keep_checkpoints=(2,)))
            full, split = OUT / f"ddp_{arm}" / "full", OUT / f"ddp_{arm}" / "split"
            R.train(cfg, manifest, [root], full, device="cpu", dist=ctx, log=lambda _: None)
            if rank == 0:
                split.mkdir(parents=True)
                shutil.copyfile(full / "checkpoint_step0000002.pt", split / "checkpoint.pt")
            dist.barrier()
            R.train(cfg, manifest, [root], split, device="cpu", dist=ctx, log=lambda _: None)
            if flag_runs and arm == "CN":
                # historical checkpoint (no marker) + flag on -> must be refused before training
                legacy = OUT / "cross_legacy_flag_on"
                if rank == 0:
                    legacy.mkdir(parents=True)
                    shutil.copyfile(full / "checkpoint_step0000002.pt", legacy / "checkpoint.pt")
                dist.barrier()
                try:
                    R.train(cfg, manifest, [root], legacy, device="cpu", dist=ctx, log=lambda _: None,
                            contrastive_resume_warmup=True)
                    result = "ACCEPTED"
                except ValueError as exc:
                    result = f"REFUSED: {exc}"
                (OUT / f"cross_legacy_flag_on.rank{rank}.txt").write_text(result)
                dist.barrier()
    finally:
        dist.destroy_process_group()


def ddp(flag_runs=False):
    OUT.mkdir(parents=True, exist_ok=True)
    mp.spawn(_ddp, args=(2, OUT / "store", flag_runs), nprocs=2, join=True)


def cross_single():
    """new checkpoint (marker) + flag off -> must be refused; also flag on without DDP."""
    root, manifest, pose = paths()
    torch.set_num_threads(1)
    cfg = _config(pose, "CN")
    cfg = replace(cfg, schedule=replace(cfg.schedule, keep_checkpoints=(2,)))
    src = OUT / "single_CN" / "full" / "checkpoint_step0000002.pt"
    marked = OUT / "cross_marker_flag_off"
    marked.mkdir(parents=True)
    state = torch.load(src, weights_only=False)
    from wearusfm.training.ddp_resume import POLICY
    state["ddp_resume_policy"] = POLICY
    torch.save(state, marked / "checkpoint.pt")
    before = (marked / "checkpoint.pt").read_bytes()
    res = {}
    try:
        R.train(cfg, manifest, [root], marked, log=lambda _: None)
        res["marker_flag_off"] = "ACCEPTED"
    except ValueError as exc:
        res["marker_flag_off"] = f"REFUSED: {exc}"
    res["marker_ckpt_unchanged"] = (marked / "checkpoint.pt").read_bytes() == before
    res["marker_dir_files"] = sorted(p.name for p in marked.iterdir())
    try:
        R.train(cfg, manifest, [root], OUT / "cross_flag_single", log=lambda _: None, contrastive_resume_warmup=True)
        res["flag_on_single_process"] = "ACCEPTED"
    except ValueError as exc:
        res["flag_on_single_process"] = f"REFUSED: {exc}"
    (OUT / "cross_single.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if MODE == "data":
        DATA.mkdir(parents=True)
        root, manifest, pose = _pose_setup(DATA)
        (DATA / "meta.json").write_text(json.dumps({"root": str(root), "manifest": str(manifest), "pose": str(pose)}))
    elif MODE == "equiv":
        single()
        ddp()
    elif MODE == "cross":
        single()
        cross_single()
        ddp(flag_runs=True)
