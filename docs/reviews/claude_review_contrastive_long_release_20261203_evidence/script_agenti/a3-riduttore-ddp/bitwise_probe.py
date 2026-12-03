"""Q2: does reading _get_zeros_like_grad_buckets after backward change grads, weights or later steps?

Two Gloo processes, small mixed model, AdamW, 6 steps. Run A without reading, run B reading after
every backward (before optimizer). Compare grads after each backward, weights after each step,
RNG states and bucket layout, bit for bit. Also: rebuild-step coverage (step 0 construction, step 1 rebuilt).
"""
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "src")
from wearusfm.training.ddp_layout import bucket_layout  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a = torch.nn.Linear(16, 32)
        self.b = torch.nn.Linear(32, 16)
        self.head = torch.nn.Linear(16, 4)
        self.scale = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))

    def forward(self, x):
        h = torch.nn.functional.dropout(torch.relu(self.a(x)), 0.3, self.training)
        return (self.head(self.b(h)).double() * self.scale).pow(2).mean()


def run(rank, store, read, out):
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    torch.set_num_threads(1)
    net = Net()
    ddp = torch.nn.parallel.DistributedDataParallel(net, bucket_cap_mb=0.002)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    torch.manual_seed(123 + rank)
    log = {"grads": [], "weights": [], "rng": [], "layouts": []}
    for step in range(6):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(8, 16)
        ddp(x).backward()
        if read:
            log["layouts"].append(bucket_layout(ddp.reducer._get_zeros_like_grad_buckets(), net))
        log["grads"].append([p.grad.clone() for p in net.parameters()])
        log["rng"].append(torch.get_rng_state().clone())
        opt.step()
        log["weights"].append([p.detach().clone() for p in net.parameters()])
    torch.save(log, Path(out) / f"{'B' if read else 'A'}.rank{rank}.pt")
    dist.destroy_process_group()


def main():
    with tempfile.TemporaryDirectory(dir=os.environ["PROBE_TMP"]) as tmp:
        for read in (False, True):
            store = Path(tmp) / f"store{int(read)}"
            mp.spawn(run, args=(str(store), read, tmp), nprocs=2, join=True)
        for rank in range(2):
            a = torch.load(Path(tmp) / f"A.rank{rank}.pt")
            b = torch.load(Path(tmp) / f"B.rank{rank}.pt")
            for key in ("grads", "weights"):
                same = all(torch.equal(x, y) and x.dtype == y.dtype for s1, s2 in zip(a[key], b[key]) for x, y in zip(s1, s2))
                print(f"rank {rank} {key} bitwise identical over 6 steps: {same}")
            print(f"rank {rank} rng identical: {all(torch.equal(x, y) for x, y in zip(a['rng'], b['rng']))}")
            lay = b["layouts"]
            print(f"rank {rank} layout step0 != step1 (rebuild visible): {lay[0] != lay[1]}; steps 1..5 stable: "
                  f"{all(l == lay[1] for l in lay[1:])}; buckets step0={len(lay[0])} step1={len(lay[1])}")


if __name__ == "__main__":
    main()
