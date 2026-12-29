"""Controlli indipendenti: fuga (jepa_losses del candidato, 2000/2048 Hz con gain -0,7), vicini disponibili letti dal mixer, denominatore fisso ai token, baseline GRABMyo, resto finale, memoria dei pesi."""
import sys, json, math, copy, numpy as np, torch
from dataclasses import replace
from types import SimpleNamespace as NS
import wearusfm; print(wearusfm.__file__); assert '/review_spatial_20261229/wt/src/' in wearusfm.__file__
from test_channel_codes import _dict
from wearusfm.ingest import emg2pose, emg2qwerty, capgmyo, csl_hdemg, grabmyo
from wearusfm.model import channel_codes as CC, fm as FM
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
from wearusfm.model.spatial_mixing import SpatialMixer
from wearusfm.model.pose_head import latent_mean
from wearusfm.training import masking as MK
from wearusfm.data import pretraining_loader as L
SP=MK.MaskSpec(ratio=.5,share_short=.15,share_medium=.25,share_long=.2,share_spatial=.4,short=(1,2),medium=(4,12),long=(20,80),slab_fraction=.5,max_spatial_fraction=.5)
M={'emg2pose':_dict(emg2pose.build_montage_metadata('u','s','left')),'emg2qwerty':_dict(emg2qwerty.build_montage_metadata('u','s')),'grabmyo':_dict(grabmyo.build_montage_metadata(1,1)),'csl':_dict(csl_hdemg.build_montage_metadata(1,1))}
lay={k:CC.layout_from_montage(m) for k,m in M.items()}; cod={k:CC.anatomy_codes(m) for k,m in M.items()}
def mask(k,P,Pm,rng): return MK.generate_mask(lay[k],cod[k].compartment_weights.argmax(1),P,Pm,False,SP,rng)[0]
def packed(names,sig,fs):
    return ModelInputs(sig,fs,codes_to_tensors(CC.pack_codes([cod[k] for k in names])),sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(lay[k],8) for k in names])),[lay[k].n_channels for k in names],torch.as_tensor(np.concatenate([lay[k].qc_valid for k in names])))
print('\n[A] fuga: posa, z e local con campioni nascosti sostituiti (valori ~1e4), gain anello/griglia -0,7 e +0,7')
torch.manual_seed(0); cfg=FMConfig(dim=32,n_heads=4,k_latents=8,local_layers=1,backbone_layers=2,decoder_layers=1,muscle_dropout=0.,window_ms=100.,tokenizer_activation='gelu',pose_head=True,multiscale_anchor=True,spatial_mixing=True)
mod=WearUsFM(cfg).eval(); torch.nn.init.normal_(mod.pose_head.out.weight,0,.1); ok=tot=0; sens=0
for g in (-.7,.7):
    with torch.no_grad(): mod.tokenizer.spatial_mixer.gain.copy_(torch.tensor([math.atanh(g)]*2))
    for f1,f2 in ((2000.,2048.),(2048.,2000.),(1111.,200.)):
        for s in range(2):
            rng=np.random.default_rng([s,int(f1)]); names=['emg2pose','grabmyo']; P=[48,40]; fs=[f1,f2]
            n=[math.ceil(p*.025*f-1e-9) for p,f in zip(P,fs)]; sig=[torch.from_numpy(rng.normal(size=(lay[k].n_channels,m)).astype(np.float32)) for k,m in zip(names,n)]
            vis=np.concatenate([mask(k,p,48,rng) for k,p in zip(names,P)]); vt=torch.from_numpy(vis); o=0; s2=[]; s3=[]
            for x,p,f,k in zip(sig,P,fs,names):
                b=[math.ceil(q*.025*f-1e-9) for q in range(p+1)]; h=np.zeros(x.shape,bool)
                for q in range(p): h[:,b[q]:b[q+1]]=~vis[o:o+len(x),q][:,None]
                o+=len(x); h=torch.from_numpy(h); s2.append(torch.where(h,1e4*torch.randn_like(x),x)); s3.append(torch.where(h,x,x+.01))
            with torch.no_grad():
                a=mod.encode(packed(names,sig,fs),vt); b_=mod.encode(packed(names,s2,fs),vt); c=mod.encode(packed(names,s3,fs),vt)
            tot+=1; ok+=torch.equal(a.z,b_.z) and torch.equal(a.local,b_.local) and torch.equal(mod.pose_head(latent_mean(a.z)),mod.pose_head(latent_mean(b_.z))); sens+=not torch.equal(a.z,c.z)
print(f'uscite identiche {ok}/{tot}; controllo di sensibilita (campioni visibili cambiati -> uscita diversa) {sens}/{tot}')
print('\n[B] vicini disponibili sui token visibili, contati con x=impulso sul mixer vero (800 maschere, P 40-160)')
for k in ('emg2pose','emg2qwerty','grabmyo','csl'):
    st=sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(lay[k],8)])); C=lay[k].n_channels; rng=np.random.default_rng(77); cnt=np.zeros(6); full=0
    mx=SpatialMixer(); J=torch.stack([mx_ for mx_ in torch.eye(C)])  # colonne = impulsi
    with torch.no_grad(): mx.gain.fill_(math.atanh(.5))
    R=(mx(torch.eye(C),torch.ones(C,C,dtype=torch.bool),st,0).detach()-torch.eye(C)*1.5)  # fuori diagonale: -0.5/n per ogni vicino
    A=(R<-1e-6).numpy(); np.fill_diagonal(A,False); deg=A.sum(1)
    for _ in range(800 if C<50 else 150):
        P=int(rng.integers(40,161)); v=mask(k,P,P,rng).astype(bool); n=A.astype(int)@v.astype(int); cnt+=np.bincount(n[v],minlength=6); full+=((n==deg[:,None])&v).sum()
    print(k,'gradi',np.unique(deg,return_counts=True),'quote 0..4',(cnt/cnt.sum()).round(3),'tutti i vicini',round(full/cnt.sum(),4))
print('\n[C] scarto mascherato/completo sui TOKEN dopo GELU (tokenizer vero, prima di proj), solo token visibili; anello emg2pose')
T=mod.tokenizer; fe=T.frontend; rng=np.random.default_rng(3)
from scipy import signal as S
sos=S.butter(4,[20,450],btype='bandpass',fs=2000,output='sos'); d=np.minimum(np.arange(16),16-np.arange(16)); D=d[(np.arange(16)[:,None]-np.arange(16))%16]
A=np.zeros((16,16)); A[D==1]=1
for rho in (.3,.7):
    Lc=np.linalg.cholesky(rho**D.astype(float))
    for g in (.1,.3,.7,-.3):
        acc={}; rng=np.random.default_rng(11)
        for _ in range(8):
            v=mask('emg2pose',80,80,rng).astype(bool); av=np.repeat(v,50,1).astype(float); x=Lc@S.sosfiltfilt(sos,rng.normal(size=(16,4400)),axis=1)[:,200:-200]; x=x/np.median(np.abs(x)); xm=x*av
            def mix(z,a,modo):
                n=A@a; s=n*z-A@(z*a); return z+g*s/(np.maximum(n,1) if modo=='cand' else 2)*a
            F=lambda z: torch.nn.functional.gelu((fe(torch.from_numpy(z)[None],2000.)[0]*T.fe_gain)).detach().numpy()
            ff=F(mix(x,np.ones_like(av),'cand')); f0=F(x)
            for k,y,r in (('C0',xm,f0),('cand',mix(xm,av,'cand'),ff),('fisso',mix(xm,av,'fisso'),ff)):
                u=acc.setdefault(k,[0,0]); q=F(y); u[0]+=((q-r)[v]**2).sum(); u[1]+=(r[v]**2).sum()
        e={k:(a/b)**.5 for k,(a,b) in acc.items()}; print(f'rho {rho} t {g:+.1f}',{k:round(z,3) for k,z in e.items()},f"riduzione del denominatore fisso {100*(1-e['fisso']/e['cand']):.1f}%")
print('\n[D] baseline WFDB costante: dopo il passa-banda del loader')
x=rng.normal(size=(2,8192))*100; x[1]=x[0]+5000; y=L._filter(x,2048.,(20.,450.),(50.,60.)); print('scarto relativo fra canale senza e con baseline +5000:',float(np.abs(y[0]-y[1]).max()/y[0].std()))
print('\n[E] resto finale alle fs vere del progetto, anche 4000 e 1259,26 Hz')
c2=NS(patch_ms=25.,max_window_s=4.,min_window_s=1.,align_ms=200.,run_margin_s=.2); r=np.random.default_rng(5); bad=n_=0
for f in (200.,1000.,1111.,1259.2592592592594,1926.,2000.,2048.,4000.,5120.):
    for _ in range(5000):
        e=int(r.integers(int(f),int(9*f))); s=int(r.integers(0,3000)); an=int(r.integers(0,s+1)); w=L.window_at(NS(fs=f,runs=[]),c2,(None,s,s+e,an),math.ceil((s-an)/(.2*f)-1e-9)+int(r.integers(0,20)))
        if w is None: continue
        m=w.stop-w.start; n_+=1; bad+=math.ceil(math.floor(m/f/.025+1e-9)*.025*f-1e-9)!=m
print('finestre',n_,'con resto',bad)
print('\n[F] byte dei pesi del kernel per finestra di 4 s salvati quando il segnale richiede gradiente')
for f in (2000.,2048.):
    n=int(4*f); 
    for rq in (False,True):
        seen={}
        def pack(t): s=t.untyped_storage(); seen[s.data_ptr()]=s.nbytes(); return t
        x=torch.randn(16,n,requires_grad=rq)
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t): fe(x[None],f)
        print('fs',f,'ingresso con gradiente',rq,'MB unici salvati',round(sum(seen.values())/1e6,1))
