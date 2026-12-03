import json, runpy, hashlib
from pathlib import Path
import torch
from contrastive_prepare import config_from_dict
from wearusfm.training import run as R
from wearusfm.model.fm import WearUsFM
AREA=Path('results/infra/contrastive_targets_20261118')
B=AREA/'benchmark_execution_20261121'
files=runpy.run_path(str(AREA/'training_proposal_20261202/prepare_recipes.py'))['candidate_files']()
plan=json.load(open(AREA/'training_proposal_20261202/plan.json'))
for name,data in sorted(files.items()):
    arm,end=name.split('.')[:2]; end=int(end)
    assert hashlib.sha256(data).hexdigest()==plan['config_sha256'][name], name
    cfg=config_from_dict(json.loads(data))
    written=json.loads(json.dumps(R.config_to_dict(cfg),indent=1))
    orig=json.load(open(B/arm/'config.json')); orig['max_steps']=end; orig['schedule']['keep_checkpoints']=[5000,19618]
    c1=json.dumps(written,sort_keys=True,separators=(',',':'),allow_nan=False)
    c2=json.dumps(orig,sort_keys=True,separators=(',',':'),allow_nan=False)
    prof=hashlib.sha256(json.dumps(R.config_to_dict(cfg),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    print(name,'canon_equal',c1==c2,'profile_sha==readout_sha',prof==hashlib.sha256(c1.encode()).hexdigest())
    if end==5000:
        torch.manual_seed(0)
        st=WearUsFM(cfg.model)
        from wearusfm.training.contrastive_objectives import attach_contrastive_head
        attach_contrastive_head(st)
        named=[(n,p) for n,p in st.named_parameters() if p.requires_grad]
        ddp_order=[p for m in R._Objective(st).modules() for p in m.parameters(recurse=False) if p.requires_grad]
        same=[id(p) for _,p in named]==[id(p) for p in ddp_order]
        print(' requires_grad',len(named),'all',sum(1 for _ in st.parameters()),'numel_grad',sum(p.numel() for _,p in named),'numel_all',sum(p.numel() for p in st.parameters()),'ddp_order_same',same)
        if arm!='C0':
            h=json.loads((B/arm/'trace-0.ddp.jsonl').read_bytes().splitlines()[0])
            idx=[[int(i) for i in b.split()] for b in h['rebuilt_per_bucket_param_indices'].split(',')]
            sizes=[int(n) for n in h['rebuilt_bucket_sizes'].split(',')]
            flat=sorted(i for b in idx for i in b)
            print(' hist buckets',len(idx),'params',len(flat),'complete',flat==list(range(len(named))))
            for b,s in zip(idx,sizes):
                n=sum(named[i][1].numel()*named[i][1].element_size() for i in b); dts={str(named[i][1].dtype) for i in b}
                print('  bucket bytes',n,dts,'hist',s,'eq' if n==s else 'DIFF', 'first',named[b[0]][0])
