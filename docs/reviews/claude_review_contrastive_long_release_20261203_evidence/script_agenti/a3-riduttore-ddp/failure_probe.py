"""Q1/Q5: record_layout failure on a SINGLE rank, two Gloo processes, real DDP reducer.

Cases: ok (initial then resume, same layout); exists (rank 1 receipt pre-created -> OSError);
mismatch (rank 1 initial receipt altered but self-consistently hashed -> resume differs);
missing (rank 1 initial receipt deleted). Every rank must return the same verdict, no hang.
"""
import json
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "src")
from wearusfm.training import ddp_layout  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a = torch.nn.Linear(16, 32)
        self.b = torch.nn.Linear(32, 4)

    def forward(self, x):
        return self.b(torch.relu(self.a(x))).pow(2).mean()


def run(rank, store, folder, case, results):
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    net = Net()
    ddp = torch.nn.parallel.DistributedDataParallel(net, bucket_cap_mb=0.002)
    ctx = SimpleNamespace(rank=rank, world_size=2)
    folder = Path(folder)
    for _ in range(2):
        ddp(torch.randn(4, 16)).backward()
    first = ddp_layout.record_layout(ddp, net, ctx, folder, "CN", 5000, None)
    dist.barrier()
    if rank == 1 and case == "exists":
        (folder / "ddp_layout.step0005001.rank1.json").write_text("{}")
    if rank == 1 and case == "mismatch":
        path = folder / "ddp_layout.step0005000.rank1.json"
        rec = json.loads(path.read_text())
        rec["layout"][0]["members"].reverse()
        rec["layout_sha256"] = ddp_layout._layout_sha(rec["layout"])
        path.write_text(json.dumps(rec))
    if rank == 1 and case == "missing":
        (folder / "ddp_layout.step0005000.rank1.json").unlink()
    dist.barrier()
    ddp(torch.randn(4, 16)).backward()
    second = ddp_layout.record_layout(ddp, net, ctx, folder, "CN", 5001, 5000)
    Path(results, f"{case}.{rank}.json").write_text(json.dumps([first, second]))
    dist.destroy_process_group()


def main():
    base = os.environ["PROBE_TMP"]
    for case in ("ok", "exists", "mismatch", "missing"):
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            mp.spawn(run, args=(str(Path(tmp) / "store"), str(out), case, tmp), nprocs=2, join=True)
            verdicts = [json.loads(Path(tmp, f"{case}.{r}.json").read_text()) for r in range(2)]
            print(case, "same verdict on both ranks:", verdicts[0] == verdicts[1], "->", verdicts[0])


if __name__ == "__main__":
    main()
