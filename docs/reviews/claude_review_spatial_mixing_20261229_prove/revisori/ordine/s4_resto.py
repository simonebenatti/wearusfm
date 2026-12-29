"""end == T per ogni finestra che il loader puo' costruire (window_at), su tutte le fs e n_patch 40..160; e controllo con finestre non allineate."""
from comune import *; import math
from types import SimpleNamespace as NS
from wearusfm.data import pretraining_loader as L
cfg=NS(patch_ms=25.,max_window_s=4.,min_window_s=1.,align_ms=200.,run_margin_s=.2)
tot=bad=0; r=np.random.default_rng(0)
for fs in (200.,1000.,1111.,1926.,2000.,2048.,5120.):
  loc=0
  for _ in range(20000):
    e=int(r.integers(int(1.0*fs),int(9*fs))); s=int(r.integers(0,3000)); an=int(r.integers(0,s+1)); view=NS(fs=fs,runs=[])
    k0=math.ceil((s-an)/(.2*fs)-1e-9); k=k0+int(r.integers(0,20)); w=L.window_at(view,cfg,(None,s,s+e,an),k)
    if w is None: continue
    n=w.stop-w.start; p=math.floor(n/fs/.025+1e-9); end=math.ceil(p*.025*fs-1e-9); tot+=1; ko=(end!=n or p!=w.n_patches); bad+=ko; loc+=1
  print('fs',fs,'finestre',loc,'con resto finora',bad)
print('TOTALE',tot,'finestre; con campioni dopo end:',bad)
# fuori dal loader: finestre arbitrarie
for fs,n in ((2000.,11790),(200.,1003),(2048.,4096),(1926.,3852)):
  p=math.floor(n/fs/.025+1e-9); end=math.ceil(p*.025*fs-1e-9); print('arbitraria',fs,n,'resto campioni',n-end,'ms',round((n-end)/fs*1000,2))
