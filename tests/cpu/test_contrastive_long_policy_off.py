"""Numerical equivalence of the signed source bridge with the policy off.

A clean subprocess per source runs the real calibration and the three short
benchmark arms on the same small EMG fixture, including reloads at step two.
Set WEARUSFM_EQUIVALENCE_RANKS=2 for the same comparison on two Gloo ranks.
"""
from datetime import timedelta
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def worker(rank, world, source, paths, output):
    import torch
    import torch.distributed as dist
    from dataclasses import replace
    from test_contrastive_runtime import _config
    from wearusfm.training import run as trainer

    assert Path(trainer.__file__).resolve() == Path(source) / "wearusfm/training/run.py"
    torch.set_num_threads(1)
    output = Path(output)
    root, manifest, pose = map(Path, paths)
    ctx = None
    if world > 1:
        dist.init_process_group("gloo", init_method=(output / "gloo").as_uri(), rank=rank, world_size=world,
                                timeout=timedelta(seconds=90))
        ctx = trainer.DistContext(rank, world, rank)
    try:
        for label, arm, calibration in (("calibration", "CN", True), ("C0", "C0", False),
                                      ("CN", "CN", False), ("CR", "CR", False)):
            cfg = _config(pose, arm, calibration=calibration)
            cfg = replace(cfg, schedule=replace(cfg.schedule, keep_checkpoints=(2,)))
            trainer.train(cfg, manifest, [root], output / label, dist=ctx, log=lambda _: None)
            if calibration:
                continue
            resumed = output / (label + "_resume")
            if rank == 0:
                resumed.mkdir()
                shutil.copyfile(output / label / "checkpoint_step0000002.pt", resumed / "checkpoint.pt")
            if world > 1:
                dist.barrier()
            trainer.train(cfg, manifest, [root], resumed, dist=ctx, log=lambda _: None)
    finally:
        if world > 1:
            dist.destroy_process_group()


def comparable(obj):
    # The only nondeterministic JSON fields are wall-clock measurements.
    times = {"elapsed_s", "t_data_s", "t_step_s", "t_data_s_mean", "pose_panel_timing"}
    if isinstance(obj, dict):
        return {k: comparable(v) for k, v in obj.items() if k not in times}
    if isinstance(obj, list):
        return [comparable(v) for v in obj]
    return obj


def test_historical_and_release_calibration_and_benchmarks_policy_off(tmp_path):
    import torch
    from test_pose_training import _pose_setup
    from test_contrastive_runtime import _same_nested
    sys.path.insert(0, str(ROOT / "scripts"))
    from release.contrastive_long_sources import OLD_COMMIT

    repo = subprocess.check_output(["git", "-C", str(ROOT), "archive", OLD_COMMIT, "src"])
    before = tmp_path / "historical"
    with tarfile.open(fileobj=io.BytesIO(repo)) as tar:
        tar.extractall(before, filter="data")
    data = tmp_path / "data"
    data.mkdir()
    inputs = list(map(str, _pose_setup(data)))
    outputs = [tmp_path / "original", tmp_path / "candidate"]
    for source, output in zip((before / "src", ROOT / "src"), outputs):
        output.mkdir()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (source, ROOT / "tests/cpu"))),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, __file__, str(source), *inputs, str(output)], cwd=tmp_path, env=env,
                       check=True, timeout=180)
    for label in ("calibration", "C0", "CN", "CR", "C0_resume", "CN_resume", "CR_resume"):
        a, b = [d / label for d in outputs]
        assert {p.name for p in a.iterdir()} == {p.name for p in b.iterdir()}
        for p in a.iterdir():
            counterpart = b / p.name
            if p.suffix == ".pt":
                _same_nested(torch.load(str(p), weights_only=False), torch.load(str(counterpart), weights_only=False))
            elif p.suffix == ".jsonl":
                def records(file):
                    return [comparable(json.loads(line)) for line in file.read_text().splitlines()]
                assert records(p) == records(counterpart), (label, p.name)
            elif p.suffix == ".json":
                assert comparable(json.loads(p.read_bytes())) == comparable(json.loads(counterpart.read_bytes())), (label, p.name)
            else:
                assert p.read_bytes() == counterpart.read_bytes(), (label, p.name)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    src, root, manifest, pose, out = sys.argv[1:]
    world = int(os.environ.get("WEARUSFM_EQUIVALENCE_RANKS", "1"))
    assert world in (1, 2)
    args = (world, src, (root, manifest, pose), out)
    if world == 1:
        worker(0, *args)
    else:
        mp.spawn(worker, args=args, nprocs=world)
