import sys, json, hashlib
from pathlib import Path
import torch
A, B = Path(sys.argv[1]), Path(sys.argv[2])
TIMING = {"t_data_s","t_step_s","elapsed_s","gpu_max_memory_gib","environment","elapsed","prepare_s","evaluations_s","total_s","pose_panel_timing","t_data_s_mean"}
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k,v in o.items() if k not in TIMING}
    if isinstance(o, list): return [strip(v) for v in o]
    return o
def same(a,b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a, dict): return isinstance(b, dict) and set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return type(a) is type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
fa = sorted(p.relative_to(A) for p in A.rglob("*") if p.is_file() and "store" not in p.name)
fb = sorted(p.relative_to(B) for p in B.rglob("*") if p.is_file() and "store" not in p.name)
print("file lists equal:", fa==fb, len(fa))
n_bytes=n_sem=0; bad=[]
for rel in fa:
    a, b = (A/rel).read_bytes(), (B/rel).read_bytes()
    if a==b: n_bytes+=1; continue
    if rel.suffix==".pt":
        ok = same(torch.load(A/rel, weights_only=False), torch.load(B/rel, weights_only=False))
    elif rel.suffix==".jsonl":
        ok = [strip(json.loads(l)) for l in a.decode().splitlines()]==[strip(json.loads(l)) for l in b.decode().splitlines()]
    elif rel.suffix==".json":
        ok = strip(json.loads(a))==strip(json.loads(b))
    else: ok=False
    if ok: n_sem+=1
    else: bad.append(str(rel))
print("byte-identical:", n_bytes, "equal apart from timing / pickled-equal:", n_sem, "DIFFERENT:", bad)
