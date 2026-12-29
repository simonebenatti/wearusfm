"""Prove sintetiche: (a) budget di spostamento del gain con AdamW e lo schedule vero; (b) risposta spaziale; (c) commutazione col frontend;
(d) vicini visibili sotto maschera negli anelli; (e) quanta parte del contrasto con segno resta leggibile linearmente DOPO GELU."""
import json, sys, math, numpy as np, torch, wearusfm
torch.set_num_threads(1); print("wearusfm:", wearusfm.__file__)
WT="/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt"; assert wearusfm.__file__.startswith(WT+"/src")
from backbone_delta_check import synthetic_input
from contrastive_prepare import config_from_dict
from wearusfm.training.run import _lr_at
from wearusfm.training.masking import generate_mask
from wearusfm.model import channel_codes as cc
from wearusfm.ingest import emg2pose
from wearusfm.ingest.common import montage_to_dict
from wearusfm.model.patch_tokens import PatchTokenizer
from wearusfm.model.frontend import window_kwargs
cfg=config_from_dict(json.load(open(WT+"/results/infra/spatial_mixing_20261227/config_49046.json")))
lr=np.array([_lr_at(s,cfg) for s in range(49046)])
print("\n(a) somma dei LR = spostamento massimo ~ con gradiente di segno costante (Adam: passo ~ lr)")
M=[64,576,1962,5000,19618,39237,49046]
for m in M: print(f"  passo {m:6d}: somma LR {lr[:m].sum():.5f}  tanh {math.tanh(lr[:m].sum()):.4f}")
rng=np.random.default_rng(0)
def adamw(snr,rho=0.,n=4000):
    """n repliche scalari; gradiente = snr + rumore N(0,1) indipendente fra passi. AdamW vero (beta .9/.999, wd .05)"""
    a=np.zeros(n);m=np.zeros(n);v=np.zeros(n);out={}
    for s in range(49046):
        g=snr+rng.standard_normal(n); m=.9*m+.1*g; v=.999*v+.001*g*g
        a*=1-lr[s]*.05; a-=lr[s]*(m/(1-.9**(s+1)))/(np.sqrt(v/(1-.999**(s+1)))+1e-8)
        if s+1 in M: out[s+1]=(a.mean(),a.std())
    return out
for snr in (0.,.01,.03,.1):
    o=adamw(snr); print(f"  gradiente medio/sd={snr}: "+"  ".join(f"{k}: {x:+.4f}+-{y:.4f}" for k,(x,y) in o.items()))
print(f"  weight decay cumulato exp(-wd*somma lr)={math.exp(-.05*lr.sum()):.3f}")
print("\n(b) guadagno per modo spaziale dell'anello da 16: H(k)=1+t(1-cos(2 pi k/16)); modo comune k=0 sempre 1")
for t in (-1.,-.5,.02,.1,.5,1.): print(f"  t={t:+.2f}: "+" ".join(f"k{k}={1+t*(1-math.cos(2*math.pi*k/16)):+.3f}" for k in range(9)))
print("  rapporto massimo modo alternato/modo comune = 3; differenza pura (modo comune annullato) irraggiungibile")
for n in (16,8,4): print(f"  anello da {n}: modo k=1 a t=0,5 -> {1+.5*(1-math.cos(2*math.pi/n)):.3f}; angolo fra vicini {360/n:.1f} gradi")
print("  var(contrasto)/var(x) = 1+(1+r2)/2-2 r1 con due vicini, 2-2 r1 con uno:")
for r1,r2 in ((0,0),(.3,.1),(.5,.25),(.8,.6),(.9,.8)): print(f"    r1={r1} r2={r2}: RMS con 2 vicini {math.sqrt(1+(1+r2)/2-2*r1):.3f}, con 1 {math.sqrt(2-2*r1):.3f}")
torch.manual_seed(0); tok=PatchTokenizer(384,tokenizer_activation="gelu",spatial_mixing=True,**dict(patch_ms=25.,**window_kwargs(25.,100.)))
inp=synthetic_input(); x=inp.signals[0]; av=torch.ones_like(x,dtype=torch.bool); mix=tok.spatial_mixer
with torch.no_grad():
    mix.gain[:]=torch.tensor([.7,-.4]); fe=lambda z: tok.frontend(z[None],2000.)[0]*tok.fe_gain
    h=fe(x); a=fe(mix(x,av,inp.sets,0)); nb=inp.sets["index"][:,1:3]; c=h-h[nb].mean(1); b=h+math.tanh(.7)*c
print("\n(c) frontend(mix(x)) contro h + t*(h - media h vicini): errore relativo %.2e; filtri d_fe=%d"%(float((a-b).norm()/a.norm()),h.shape[-1]))
print("\n(d) vicini visibili a distanza 1 per token visibile, maschera vera della ricetta, 160 patch")
meta=montage_to_dict(emg2pose.build_montage_metadata("s","s","left"),[True]*16); lay=cc.layout_from_montage(meta); I=np.asarray(inp.sets["index"][:,1:3])
cnt=np.zeros(3);tr=0;tot=0;vis=0
for s in range(400):
    v,_=generate_mask(lay,np.zeros(16,int),160,160,False,cfg.loader.mask,np.random.default_rng(s)); n=v[I].sum(1)
    cnt+=np.bincount(n[v],minlength=3); both=v[:,1:]&v[:,:-1]; tr+=((n[:,1:]!=n[:,:-1])&both).sum(); tot+=both.sum(); vis+=v.mean()
print("  anello 16 emg2pose: 0/1/2 vicini = "+" / ".join(f"{100*q:.1f}%" for q in cnt/cnt.sum())+f"; token visibili {100*vis/400:.1f}%; coppie di patch visibili contigue in cui cambia il numero di vicini {100*tr/tot:.1f}%; senza maschera 100% a 2")
print("\n(e) R2 lineare (ridge, meta' delle finestre tenuta fuori) del contrasto h_i-media(h_j), 64 filtri, dai valori DOPO GELU di i e dei due vicini")
from scipy import signal as sps
sos=sps.butter(4,[20,450],btype="bandpass",fs=2000,output="sos")
def r2(X,Y,l=1e-3):
    n=len(X)//2; mu,sd=X[:n].mean(0),X[:n].std(0)+1e-9; A=np.c_[(X-mu)/sd,np.ones(len(X))]; W=np.linalg.solve(A[:n].T@A[:n]+l*n*np.eye(A.shape[1]),A[:n].T@Y[:n]); e=Y[n:]-A[n:]@W
    return 1-(e**2).sum()/((Y[n:]-Y[:n].mean(0))**2).sum()
for shared in (0.,.7,.9):
  for scale in (.3,1.,3.):
    r=np.random.default_rng(5); T=2000*60; z=shared**.5*r.normal(size=(1,T))+(1-shared)**.5*r.normal(size=(16,T)); z=sps.sosfiltfilt(sos,z,axis=-1); z=scale*z/z.std()
    with torch.no_grad(): H=(tok.frontend(torch.from_numpy(z)[None],2000.)[0]*tok.fe_gain); G=torch.nn.functional.gelu(H).numpy(); H=H.numpy()
    i=0; j,k=I[0]; Y=H[i]-(H[j]+H[k])/2; g=np.concatenate([G[i],G[j],G[k]],1); P=len(Y)
    gt=np.concatenate([g[1:-1],g[:-2],g[2:]],1)
    pw=np.concatenate([g[:, :]**2],1)
    print(f"  corr fra canali {shared:.1f}, scala {scale:.1f}: stesso istante R2={r2(g,Y):.3f}; con patch -1,+1 R2={r2(gt,Y[1:-1]):.3f}  ({P} patch)")
