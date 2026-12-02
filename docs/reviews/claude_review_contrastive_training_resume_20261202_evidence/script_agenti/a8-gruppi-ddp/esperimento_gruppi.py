"""Esperimento CPU/Gloo: gruppi DDP ricostruiti nel continuo (ordine del passo 1) e nella ripresa
(ordine del batch del passo 3), nei tre bracci, con e senza backward preparatorio.
Gruppi piccoli forzati (bucket_cap_mb) per avere piu' gruppi sul modello minuscolo."""
import json
import shutil
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_contrastive_runtime import _config, _same_nested
from test_pose_training import _pose_setup
from wearusfm.training import run as trainer
import wearusfm.training.ddp_resume as ddp_resume

ARMS = ("C0", "CN", "CR")
FIELDS = ("bucket_sizes", "rebuilt_bucket_sizes", "rebuilt_per_bucket_param_indices", "has_rebuilt_buckets")
CAP_MB = float(sys.argv[2]) if len(sys.argv) > 2 else 0.002


def _train(cfg, root, manifest, out, ctx, record, label, **kw):
    from torch.nn.parallel import DistributedDataParallel
    holder = {}

    def wrap(student, cfg_, ctx_, device):
        unused = bool(cfg_.model.rvq_codes) or bool(cfg_.model.keep_readout)
        ddp = DistributedDataParallel(trainer._Objective(student), device_ids=None,
                                      find_unused_parameters=unused, bucket_cap_mb=CAP_MB)
        holder["ddp"] = ddp
        return ddp

    with patch.object(trainer, "_ddp_wrap", wrap):
        summary = trainer.train(cfg, manifest, [root], out, device="cpu", dist=ctx, log=lambda _: None, **kw)
    data = holder["ddp"]._get_ddp_logging_data()
    record[label] = {k: data.get(k) for k in FIELDS}
    record[label]["stopped"] = summary["stopped"]
    return summary


def _worker(rank, tmp, root, manifest, pose):
    world = 4
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp / "store").as_uri(), rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    record = {}
    try:
        ctx = trainer.DistContext(rank, world, rank)
        for arm in ARMS:
            cfg = _config(pose, arm)
            cfg = replace(cfg, model=replace(cfg.model, muscle_dropout=.25),
                          schedule=replace(cfg.schedule, keep_checkpoints=(2, 3)))
            full, warm, cold = (tmp / arm / n for n in ("continuous", "warm", "cold"))
            _train(cfg, root, manifest, full, ctx, record, f"{arm}/continuous", contrastive_resume_warmup=True)
            if rank == 0:
                for d in (warm, cold):
                    d.mkdir()
                    shutil.copyfile(full / "checkpoint_step0000002.pt", d / "checkpoint.pt")
            dist.barrier()
            _train(cfg, root, manifest, warm, ctx, record, f"{arm}/warm", contrastive_resume_warmup=True)
            dist.barrier()
            # Controllo negativo: stessa politica dichiarata, ma backward preparatorio soppresso.
            with patch.object(ddp_resume, "prepare_reducer", lambda *a, **k: None):
                _train(cfg, root, manifest, cold, ctx, record, f"{arm}/cold", contrastive_resume_warmup=True)
            dist.barrier()
        (tmp / f"record.rank{rank}.json").write_text(json.dumps(record, indent=1))
    finally:
        dist.destroy_process_group()


def _equal(a, b):
    try:
        _same_nested(a, b)
        return True
    except AssertionError:
        return False


def main():
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=False)
    root, manifest, pose = _pose_setup(tmp)
    mp.spawn(_worker, args=(tmp, root, manifest, pose), nprocs=4, join=True)
    recs = [json.loads((tmp / f"record.rank{r}.json").read_text()) for r in range(4)]
    print("CAP_MB", CAP_MB)
    for label in recs[0]:
        same_ranks = all(r[label] == recs[0][label] for r in recs)
        x = recs[0][label]
        print(label, "| ranghi uguali:", same_ranks, "| costruzione:", x["bucket_sizes"], "| ricostruiti:", x["rebuilt_bucket_sizes"])
        print("    indici:", x["rebuilt_per_bucket_param_indices"])
    for arm in ARMS:
        c = recs[0][f"{arm}/continuous"]["rebuilt_per_bucket_param_indices"]
        for leg in ("warm", "cold"):
            print(arm, leg, "ordine ricostruito uguale al continuo:",
                  recs[0][f"{arm}/{leg}"]["rebuilt_per_bucket_param_indices"] == c)
    print("tra bracci uguali (continuo):",
          len({recs[0][f'{a}/continuous']['rebuilt_per_bucket_param_indices'] for a in ARMS}) == 1)
    keys = ("student", "teacher", "optimizer", "contrastive_state", "rank_rng", "torch_rng")
    for arm in ARMS:
        for fn in ("checkpoint_step0000003.pt", "checkpoint.pt"):
            ref = torch.load(tmp / arm / "continuous" / fn, weights_only=False)
            for leg in ("warm", "cold"):
                other = torch.load(tmp / arm / leg / fn, weights_only=False)
                print(arm, leg, fn, {k: _equal(ref[k], other[k]) for k in keys})


if __name__ == "__main__":
    main()
