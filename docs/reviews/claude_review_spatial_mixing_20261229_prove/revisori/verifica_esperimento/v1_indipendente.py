"""Prove indipendenti (solo segnali sintetici e metadati dei montaggi)."""
import json, math, numpy as np, torch, wearusfm
WT="/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt"; print(wearusfm.__file__); assert wearusfm.__file__.startswith(WT+"/src")
torch.set_num_threads(1)
from backbone_delta_check import synthetic_input
from contrastive_prepare import config_from_dict
from wearusfm.model import channel_codes as cc
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.spatial_mixing import SpatialMixer
from wearusfm.model.fm import WearUsFM
from wearusfm.training.run import _lr_at
from wearusfm.training.masking import generate_mask
from wearusfm.ingest import emg2pose,emg2qwerty,grabmyo,capgmyo,csl_hdemg,ninapro_std,ninapro_db5,ninapro_db6,ninapro_db8,ninapro_db10,putemg,camargo
from wearusfm.ingest.common import montage_to_dict
cfg=config_from_dict(json.load(open(WT+"/results/infra/spatial_mixing_20261227/config_49046.json"))); q=cfg.contrastive["coverage_quotas"]
def sets(m,k=8): 
    d=montage_to_dict(m,[True]*m.n_channels); l=cc.layout_from_montage(d); return l,sets_to_tensors(cc.pack_attention_sets([cc.attention_sets(l,k)]))
print("\n(1) risposta spaziale misurata sul modulo vero: matrice M da impulsi, autovalori sull'anello da 16")
l,s=sets(emg2pose.build_montage_metadata("s","s","left")); mx=SpatialMixer()
for t in (-.5,.5,.999999):
    with torch.no_grad():
        mx.gain[:]=math.atanh(t); M=mx(torch.eye(16),torch.ones(16,16,dtype=torch.bool),s,0).numpy()
    H=[(M@np.cos(2*np.pi*k*np.arange(16)/16))[0] for k in (0,1,4,8)]; print("  t=%g H(0,1,4,8)="%t,np.round(H,4), "modo comune esatto", np.abs(M.sum(1)-1).max())
print("\n(2) canali con vicini usabili per dataset (senza maschera, QC tutto valido) e passo degli anelli")
B={"emg2pose":emg2pose.build_montage_metadata("s","s","left"),"emg2qwerty":emg2qwerty.build_montage_metadata("s","s"),"grabmyo":grabmyo.build_montage_metadata(1,1),"capgmyo":capgmyo.build_montage_metadata(1),
 "csl_hdemg":csl_hdemg.build_montage_metadata(1,1),"ninapro_db2":ninapro_std.build_montage_metadata(ninapro_std.DB2,1,"right"),"ninapro_db5":ninapro_db5.build_montage_metadata(1,"right"),"ninapro_db6":ninapro_db6.build_montage_metadata(1,1,1),"ninapro_db8":ninapro_db8.build_montage_metadata(1),"putemg":putemg.build_montage_metadata(1,"sequential","2018"),"camargo2021":camargo.build_montage_metadata(1,"d")}
for sub,n in ((1,12),(1,16),(101,12),(101,16)):
    try: B[f"ninapro_db10(s{sub})"]=ninapro_db10.build_montage_metadata(sub,n)
    except Exception as e: pass
for n,m in B.items():
    l,s=sets(m); K=s["pair_type"][:,1:5]; D=s["dist"][:,1:5]; ok=((K==cc.PAIR_RING)|(K==cc.PAIR_GRID))&((D-1).abs()<=1e-5); c=ok.sum(1)
    g=[sorted(set(int((l.group==x).sum()) for x in np.unique(l.group)))]; kind="griglia" if (K==cc.PAIR_GRID).any() else "anello" if (K==cc.PAIR_RING).any() else "sparso"
    print(f"  {n:20s} canali {len(c):3d} tipo {kind:8s} dim gruppi {g[0]} vicini usati {dict(zip(*np.unique(c.numpy(),return_counts=True)))} quota {q.get(n.split('(')[0],0):.4f}")
r=["emg2pose","emg2qwerty"]; print("  quota emg2pose+emg2qwerty %.4f; griglie %.4f; griglie senza capgmyo %.4f"%(sum(q[x] for x in r),sum(q[x] for x in("hyser","csl_hdemg","capgmyo")),q["hyser"]+q["csl_hdemg"]))
print("\n(3) somma dei lr e gain con AdamW vero, gradiente coerente ma crescente (la testa di posa parte da zero)")
lr=np.array([_lr_at(i,cfg) for i in range(49046)])
def adam(f,n):
    a=m=v=0.
    for i in range(n):
        g=f(i); m=.9*m+.1*g; v=.999*v+.001*g*g; a*=1-.05*lr[i]; a+=lr[i]*(m/(1-.9**(i+1)))/(math.sqrt(v/(1-.999**(i+1)))+1e-8)
    return a
for n in (544,576,1962,49046): print(f"  passi {n}: somma lr {lr[:n].sum():.5f} costante {adam(lambda i:1.,n):.5f}" + (f" lineare {adam(lambda i:1e-3*(i+1),n):.5f} quadratico {adam(lambda i:1e-6*(i+1)**2,n):.5f}" if n<3000 else ""))
print("  GPU-ore a 0,990 s x 4 GPU: 49046 ->%.2f; 29428 ->%.2f; 39237->49046 (9809) ->%.2f; ore di calcolo 49046 ->%.2f"%tuple(x*.99*4/3600 for x in(49046,29428,9809))+"" if False else "  GPU-ore a 0,990 s x 4 GPU: 49046 -> %.2f; 29428 -> %.2f; 9809 -> %.2f; ore 49046 -> %.2f, 9809 -> %.2f"%(49046*.99*4/3600,29428*.99*4/3600,9809*.99*4/3600,49046*.99/3600,9809*.99/3600))
print("\n(4) vicini visibili, semi diversi da quelli del revisore (1000..1399)")
l,s=sets(B["emg2pose"]); I=s["index"][:,1:3].numpy(); cnt=np.zeros(3); a=b=0
for sd in range(1000,1400):
    v,_=generate_mask(l,np.zeros(16,int),160,160,False,cfg.loader.mask,np.random.default_rng(sd)); n=v[I].sum(1); cnt+=np.bincount(n[v],minlength=3); w=v[:,1:]&v[:,:-1]; a+=((n[:,1:]!=n[:,:-1])&w).sum(); b+=w.sum()
print("  0/1/2 = ",np.round(100*cnt/cnt.sum(),1)," cambi",round(100*a/b,1))
print("\n(5) maschera contro ingresso completo: scarto relativo del latente (token visibili del tokenizer), C0 (t=0) e t=+-0,5, 16 canali correlati 0,7; il divario c'e' gia' in C0")
torch.manual_seed(0); net=WearUsFM(cfg.model).eval(); inp=synthetic_input(); com=torch.randn(1,2000,generator=torch.Generator().manual_seed(1)); inp.signals[0]=.3**.5*inp.signals[0]+.7**.5*com
P=net.n_patches(inp); v,_=generate_mask(l,np.zeros(16,int),P,P,False,cfg.loader.mask,np.random.default_rng(7)); v=torch.as_tensor(v)
from wearusfm.model.fm import zero_hidden_samples
for t in (0.,-.5,.5):
    with torch.no_grad():
        net.tokenizer.spatial_mixer.gain[:]=math.atanh(t)
        A=net.tokenizer(net._spatial_inputs(inp,v),inp.fs)[0]; C=net.tokenizer(net._spatial_inputs(inp,None),inp.fs)[0]
        print(f"  t={t:+.1f}: ||mascherato-completo||/||completo|| sui token visibili {float((A-C)[v].norm()/C[v].norm()):.3f}")
print("\n(6) leggibilita' del contrasto dopo GELU: 10x dati, canali diversi, controlli")
from scipy import signal as sps
tok=net.tokenizer; sos=sps.butter(4,[20,450],btype="bandpass",fs=2000,output="sos")
def r2(X,Y,l=1e-3):
    n=len(X)//2; mu,sd=X[:n].mean(0),X[:n].std(0)+1e-9; A=np.c_[(X-mu)/sd,np.ones(len(X))]; W=np.linalg.solve(A[:n].T@A[:n]+l*n*np.eye(A.shape[1]),A[:n].T@Y[:n]); e=Y[n:]-A[n:]@W
    return 1-(e**2).sum()/((Y[n:]-Y[:n].mean(0))**2).sum()
for c in (0.,.7,.9):
  for sc in (.3,1.,3.):
    r=np.random.default_rng(99); T=2000*300; z=c**.5*r.normal(size=(1,T))+(1-c)**.5*r.normal(size=(3,T)); z=sps.sosfiltfilt(sos,z,axis=-1); z=sc*z/z.std()
    with torch.no_grad(): H=torch.cat([tok.frontend(torch.from_numpy(z[None,:,i:i+120000])[0][None],2000.)[0]*tok.fe_gain for i in range(0,T,120000)],1); G=torch.nn.functional.gelu(H).numpy()
    H=H.numpy(); Y=H[0]-(H[1]+H[2])/2
    print(f"  corr {c} scala {sc}: GELU 3 canali {r2(np.concatenate(G,1),Y):.3f}; solo canale proprio {r2(G[0],Y):.3f}; pre-GELU 3 canali {r2(np.concatenate(H,1),Y):.3f}  ({len(Y)} patch)")
