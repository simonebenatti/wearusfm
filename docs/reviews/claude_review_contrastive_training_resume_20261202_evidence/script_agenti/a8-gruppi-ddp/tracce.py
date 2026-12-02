import json,sys,glob,os,hashlib
base=sys.argv[1]; probe=sys.argv[2]
runs={f'bench/{a}':f'{base}/benchmark_execution_20261121/{a}' for a in ['C0','CN','CR']}
runs.update({f'reload/{a}':f'{base}/reloads_execution_20261121/{a}' for a in ['CN_A','CN_B','CR_A','CR_B']})
runs.update({f'probe/{a}':f'{probe}/{a}' for a in ['ordinary','warm']})
ref=None
canon={}
for name,d in runs.items():
  for r in range(4):
    p=f'{d}/trace-{r}.ddp.jsonl'
    if not os.path.exists(p): print(name,r,'NO TRACE'); continue
    rows=[json.loads(l) for l in open(p)]
    ups=[x['update'] for x in rows]
    seq=[]
    for x in rows:
      key=(x.get('has_rebuilt_buckets'),x.get('bucket_sizes'),x.get('rebuilt_bucket_sizes'),x.get('rebuilt_per_bucket_param_indices'))
      if not seq or seq[-1][1]!=key: seq.append([x['update'],key])
    out=[]
    for u,k in seq:
      idx=k[3]
      h=hashlib.sha256(str(idx).encode()).hexdigest()[:10] if idx else None
      canon.setdefault(h,idx)
      out.append((u,k[0],k[1],k[2],h))
    print(name,'rank',r,'updates',ups[0],'-',ups[-1],len(ups)); 
    for o in out: print('   ',o)
print('distinct rebuilt index lists:',{k:(None if v is None else len(v.replace(',',' ').split())) for k,v in canon.items()})
