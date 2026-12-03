"""Q3: ids from student.named_parameters() vs DDP logger rebuilt_per_bucket_param_indices, wrapper like _Objective."""
import os, sys, tempfile
from pathlib import Path
import torch, torch.distributed as dist
sys.path.insert(0, "src")
from wearusfm.training.ddp_layout import bucket_layout

class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = torch.nn.Linear(4, 8).double()
        self.frozen = torch.nn.Linear(8, 8); self.frozen.weight.requires_grad_(False)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(3)])
        self.head = torch.nn.Linear(8, 2)
    def forward(self, x):
        h = self.tok(x.double()).float()
        h = self.frozen(h)
        for b in self.blocks: h = torch.relu(b(h))
        return self.head(h).pow(2).mean()
class Objective(torch.nn.Module):
    def __init__(self, s): super().__init__(); self.student = s
    def forward(self, f): return f(self.student)
with tempfile.TemporaryDirectory(dir=os.environ["PROBE_TMP"]) as tmp:
    dist.init_process_group("gloo", init_method=(Path(tmp)/"s").as_uri(), rank=0, world_size=1)
    s = Student(); s.contrastive_head = torch.nn.Linear(2, 2)
    def fwd(m): return m(torch.randn(3, 4)) + m.contrastive_head(torch.randn(3, 2)).sum() * 0
    ddp = torch.nn.parallel.DistributedDataParallel(Objective(s), bucket_cap_mb=0.0005)
    for _ in range(3):
        ddp(fwd).backward()
    lay = bucket_layout(ddp.reducer._get_zeros_like_grad_buckets(), s)
    data = ddp._get_ddp_logging_data()
    ours = [[m["id"] for m in b["members"]] for b in lay]
    hist = [[int(x) for x in b.split()] for b in data["rebuilt_per_bucket_param_indices"].split(",")]
    print("ids match logger:", ours == hist, "| bytes match logger:", [b["bytes"] for b in lay] == [int(n) for n in data["rebuilt_bucket_sizes"].split(",")])
    print(ours, hist)
    dist.destroy_process_group()
