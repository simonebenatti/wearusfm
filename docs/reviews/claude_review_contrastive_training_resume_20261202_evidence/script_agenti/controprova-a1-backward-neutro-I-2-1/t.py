import os,torch,torch.distributed as d
os.environ.update(MASTER_ADDR="127.0.0.1",MASTER_PORT="29613")
d.init_process_group("gloo",rank=0,world_size=1)
m=torch.nn.parallel.DistributedDataParallel(torch.nn.Sequential(*[torch.nn.Linear(64,64) for _ in range(6)]),bucket_cap_mb=0.01)
for i in range(4):
    m(torch.randn(2,64)).sum().backward()
    l=m._get_ddp_logging_data(); print(i+1,l.get("has_rebuilt_buckets"),l.get("rebuilt_bucket_sizes"),l.get("bucket_sizes"))
