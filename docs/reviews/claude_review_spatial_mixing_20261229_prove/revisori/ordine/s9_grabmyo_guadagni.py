"""1) il codice d'ingest di GRABMyo scarta gain/baseline dell'header (file WFDB sintetico, gain diverso per canale).
2) quanto un guadagno diverso per canale (g_i lognormale, dev. std s in log) sporca il contrasto quando il segnale fisico e' comune (rho=0.9 e 1)."""
from comune import *; import tempfile
from pathlib import Path
from wearusfm.ingest import grabmyo as G
nomi=list(G.EMG_CHANNEL_NAMES)+['U1','U2','U3','U4']; r=np.random.default_rng(0)
with tempfile.TemporaryDirectory(dir='/Users/simonebenatti/wearusfm_local/review_spatial_20261229/ordine') as d:
    n='session1_participant1_gesture1_trial1'; gain=np.where(np.arange(32)%2,20000.,40000.); fis=np.round(r.normal(size=(500,1))*.1,4)*np.ones((1,32))
    (Path(d)/f'{n}.hea').write_text('\n'.join([f'{n} 32 2048 500']+[f'{n}.dat 16 {g}(0)/mV 16 0 0 0 0 {c}' for g,c in zip(gain,nomi)])+'\n')
    np.round(fis*gain).astype('<i2').tofile(Path(d)/f'{n}.dat'); h=G.parse_hea(Path(d)/f'{n}.hea'); x,_=G.select_emg_channels(h,G.load_dat(h,Path(d)/f'{n}.dat'))
    print('segnale fisico identico su tutti i canali; std letta F1,F2:',x[:,0].std().round(1),x[:,1].std().round(1),'rapporto',round(x[:,0].std()/x[:,1].std(),3))
for rho in (.6,.9,1.):
  for s in (0.,.1,.3,.7):
    c=r.normal(size=(1,20000)); X=(np.sqrt(rho)*c+np.sqrt(1-rho)*r.normal(size=(8,20000))); g=np.exp(s*r.normal(size=(200,8,1)))
    f=lambda z:z-.5*(np.roll(z,1,0)+np.roll(z,-1,0)); vero=f(X); q=[]
    for gi in g[:60]: k=f(gi*X)/gi; q.append(np.mean((k-vero)**2)/max(np.mean(vero**2),1e-12) if rho<1 else np.mean(k**2))
    print(f'rho={rho} dev. log-guadagno={s}: '+(f'errore/contrasto vero (varianza) = {np.median(q):.3f}' if rho<1 else f'contrasto spurio / segnale (varianza) = {np.median(q):.3f}'))
