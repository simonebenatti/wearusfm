"""Esperimento del revisore a1: disposizione dei bucket DDP per backward, continuo / ripresa calda / ripresa senza preparatorio."""
import json, shutil, sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
import torch, torch.distributed as dist, torch.multiprocessing as mp
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from test_contrastive_runtime import _config
from test_pose_training import _pose_setup
from wearusfm.training import run as trainer
from wearusfm.training import ddp_resume

def run(cfg, root, manifest, out, ctx, log, **kw):
    calls = []
    cur = []
    names = {}
    def wrap(student, c, cx, device):
        from torch.nn.parallel import DistributedDataParallel
        ddp = DistributedDataParallel(trainer._Objective(student), find_unused_parameters=False, bucket_cap_mb=0.02)
        for n, p in ddp.named_parameters():
            names[id(p)] = n
        def hook(state, bucket):
            cur.append([names.get(id(p), "?") for p in bucket.parameters()])
            if bucket.is_last():
                calls.append(list(cur)); cur.clear()
            return default_hooks.allreduce_hook(None, bucket)
        ddp.register_comm_hook(None, hook)
        return ddp
    with patch.object(trainer, "_ddp_wrap", wrap):
        s = trainer.train(cfg, manifest, [root], out, device="cpu", dist=ctx, log=lambda _: None, **kw)
    log[str(out)] = {"stopped": s["stopped"], "backwards": [[len(b) for b in c] for c in calls], "layout": calls}

def worker(rank, tmp, root, manifest, pose):
    dist.init_process_group("gloo", init_method=(tmp / "store").as_uri(), rank=rank, world_size=4, timeout=timedelta(seconds=90))
    torch.set_num_threads(1)
    ctx = trainer.DistContext(rank, 4, rank)
    log = {}
    cfg = _config(pose, "CN")
    cfg = replace(cfg, model=replace(cfg.model, muscle_dropout=.25), schedule=replace(cfg.schedule, keep_checkpoints=(2, 3)))
    full = tmp / "full"; run(cfg, root, manifest, full, ctx, log, contrastive_resume_warmup=True)
    for name in ("warm", "cold"):
        d = tmp / name
        if rank == 0:
            d.mkdir(); shutil.copyfile(full / "checkpoint_step0000002.pt", d / "checkpoint.pt")
        dist.barrier()
        if name == "warm":
            run(cfg, root, manifest, d, ctx, log, contrastive_resume_warmup=True)
        else:
            with patch.object(ddp_resume, "prepare_reducer", lambda *a, **k: None):
                run(cfg, root, manifest, d, ctx, log, contrastive_resume_warmup=True)
    if rank == 0:
        (tmp / "out.json").write_text(json.dumps(log, indent=1))
    dist.destroy_process_group()

if __name__ == "__main__":
    tmp = Path(sys.argv[1]); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    root, manifest, pose = _pose_setup(tmp)
    mp.spawn(worker, args=(tmp, root, manifest, pose), nprocs=4, join=True)
    log = json.loads((tmp / "out.json").read_text())
    for k, v in log.items():
        print(Path(k).name, v["stopped"], "bucket per backward:", v["backwards"])
    full, warm, cold = (log[str(tmp / n)] for n in ("full", "warm", "cold"))
    print("layout 1o aggiornamento vero dopo la ripresa uguale al continuo (passo 3):")
    print("  caldo:", warm["layout"][1] == full["layout"][2], " freddo:", cold["layout"][0] == full["layout"][2])
