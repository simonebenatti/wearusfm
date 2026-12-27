import json, hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).parent
r=json.loads((P/'receipt.json').read_text()); a=json.loads((P/'audit.json').read_text())
assert r['criteria_commit']=='b684ed125494b67ab32de686a0765be21b46894c'
assert r['bootstrap']==dict(draws=10000,seed=20261221,unit='user')
assert r['split']=='val' and r['official_test'] is False
counts={'p1':0,'p2':0}; decisions={}
def idx(n): return np.random.Generator(np.random.PCG64(20261221)).integers(n,size=(10000,n))
def walk(g,path=''):
 if not isinstance(g,dict): return
 if 'models' in g and 'per_user' in g:
  rows=[v for u,v in sorted(g['per_user'].items()) if v['elements']]
  n=len(rows)
  if n:
   w=np.array([v['elements'] for v in rows]); draws=idx(n) if n>=2 else None
   for m,s in g['models'].items():
    x=np.array([v['mae_deg'][m] for v in rows]); np.testing.assert_allclose(x.mean(),s['macro_deg'],atol=1e-10)
    if draws is not None:
     np.testing.assert_allclose(np.percentile(x[draws].mean(1),[2.5,97.5]),s['macro_ci95_deg'],atol=1e-10)
     np.testing.assert_allclose(np.percentile((x*w)[draws].sum(1)/w[draws].sum(1),[2.5,97.5]),s['pooled_ci95_deg'],atol=1e-10)
   counts['p1']+=1
 if 'macro_deg' in g and 'per_user' in g:
  rows=[v for u,v in sorted(g['per_user'].items())]; n=len(rows)
  if n>=2:
   draws=idx(n); assert hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest()==g['draw_sha256']
   x={k:np.array([v['mae'][k] for v in rows]) for k in rows[0]['mae']}
   x['delta_fm']=x['corrected']-x['fm']
   if 'hold' in x: x['delta_hold']=x['corrected']-x['hold']
   for k,v in x.items():
    np.testing.assert_allclose(v.mean(),g['macro_deg'][k],atol=1e-10)
    np.testing.assert_allclose(np.percentile(v[draws].mean(1),[2.5,97.5]),g['ci95_deg'][k],atol=1e-10)
   counts['p2']+=1
 for k,v in g.items():
  if isinstance(v,dict): walk(v,path+'/'+k)
p1=json.loads((P/'p1.json').read_text()); p2=json.loads((P/'p2.json').read_text())
walk(p1); walk(p2)
for m in ('fm','raw','ema'):
 assert abs(p1['all']['models'][m]['macro_deg']-a['crop_parity'][m]['mae_all_deg'])<1e-8
assert (p1['all']['windows'],p1['all']['supported_windows'],p1['all']['elements'])==(18548,16647,41195100)
for kind,g in [('window',p2['window_oracle']),('B4',p2['B']['other_session']['4']),('C',p2['C']['one'])]:
 b=g['ci95_deg'];lo,hi=b['corrected'];d='uncertain'
 if g['users']!=15: d='descriptive_only'
 elif kind=='window': d='translation_insufficient' if lo>10 else 'investigate_level_from_emg' if hi<=10 else d
 elif kind=='B4': d='far_in_B' if lo>12 else 'promising_in_B' if hi<=10.5 and b['delta_fm'][1]<0 else d
 else: d='far_in_C' if lo>11 else 'promising_in_C' if hi<=10 and b['delta_fm'][1]<0 and b['delta_hold'][1]<0 else d
 assert d==g['decision']; decisions[kind]=d
(P/'independent_verification.json').write_text(json.dumps(dict(passed=True,groups_checked=counts,decisions=decisions,criteria_commit=r['criteria_commit'],split='val',official_test=False),indent=2)+'\n')
print(counts,decisions)
