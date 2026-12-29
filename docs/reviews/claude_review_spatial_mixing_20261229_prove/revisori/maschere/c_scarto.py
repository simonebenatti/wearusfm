"""Studente mascherato contro ingresso completo: campioni e uscite del banco lineare (prima di GELU). Segnali sintetici gaussiani 20-450 Hz.
Varianti (prototipi, solo qui): cand = candidato; fisso = stesso contrasto ma denominatore = vicini validi della geometria; tutti = solo con tutti
i vicini; tok_* = stesso filtro applicato alle 64 uscite lineari del banco (commuta col filtro sui campioni quando l'ingresso e' completo)."""
from comune import *
from scipy import signal as sps
from wearusfm.model.spatial_mixing import SpatialMixer
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.frontend import ContinuousKernelFrontEnd, window_kwargs
print(wearusfm.__file__)
FS=2000; fe=ContinuousKernelFrontEnd(patch_ms=25.,**window_kwargs(25.,100.)); fe.requires_grad_(False)
sos=sps.butter(4,[20,450],btype="bandpass",fs=FS,output="sos")
def corr(lay,rho):
    r=CC.relative_geometry(lay); d=r["distance"].copy()
    if lay.topology[0]==0: d=d/(np.pi*2/lay.n_channels)
    K=np.where(np.isfinite(d),rho**np.where(np.isfinite(d),d,0),0.); w,v=np.linalg.eigh(K); return v@np.diag(np.sqrt(np.clip(w,0,None)))@v.T
def segnale(L,T,rng):
    e=sps.sosfiltfilt(sos,rng.normal(size=(len(L),T+400)),axis=1)[:,200:-200]; x=L@e; return x/x.std()
def contrasto(x,av,A,modo):
    a=A[...,None]*av[None]; n=a.sum(1); s=n*x-np.einsum("ijt,jt->it",a,x); deg=A.sum(1)[:,None]
    den={"cand":np.maximum(n,1),"fisso":np.maximum(deg,1),"tutti":np.maximum(deg,1)}[modo]
    if modo=="tutti": s=s*(n==deg)
    return s/den*av
mont={"anello 16":dic(emg2pose.build_montage_metadata("u","s","left")),"griglia 8x8":None}
h=hy(); mont["griglia 8x8"]={**h,"groups":h["groups"][:1]}
for nome,m in mont.items():
    lay=CC.layout_from_montage(m); comp=CC.anatomy_codes(m).compartment_weights.argmax(1); A=adiacenza(lay).astype(float); C=len(A); deg=A.sum(1)
    sets=sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(lay,8)])); mx=SpatialMixer().double()
    for rho in (0.3,0.7):
        L=corr(lay,rho); print(f"\n### {nome}, correlazione fra vicini {rho}: 24 finestre da 2 s, maschere vere")
        for g in (0.1,0.3,0.7,-0.3):
            rng=np.random.default_rng(7); torch.nn.init.constant_(mx.gain,float(np.arctanh(g)))
            S={}; F={}; dif=tot=0; rmsn=np.zeros((5,2)); base=[0,0]
            def acc(D,k,a,b): u=D.setdefault(k,[0.,0.]); u[0]+=float(a); u[1]+=float(b)
            for w in range(24):
                P=80; T=P*50; v,_=MK.generate_mask(lay,comp,P,P,False,SPEC,rng); av=np.repeat(v,50,1); x=segnale(L,T,rng); full=np.ones_like(av)
                yf=x+g*contrasto(x,full,A,"cand"); xm=x*av
                ys={k:xm+g*contrasto(xm,av.astype(float),A,k) for k in ("cand","fisso","tutti")}
                chk=mx(torch.from_numpy(xm),torch.from_numpy(av),sets,0).detach().numpy(); assert np.allclose(chk,ys["cand"],atol=1e-12)
                n=(A@av.astype(float))
                miss=av&(n<deg[:,None]); dif+=(np.abs(ys["cand"]-yf)[av]>1e-12).sum(); tot+=av.sum()
                for k,y in ys.items():
                    acc(S,k,((y-yf)[av]**2).sum(),(yf[av]**2).sum()); acc(S,k+" (solo toccati)",((y-yf)[miss]**2).sum(),(yf[miss]**2).sum())
                for q in range(5):
                    s=av&(n==q); rmsn[q]+=[(ys["cand"][s]**2).sum(),s.sum()]
                if w<8:
                    f=lambda z: fe(torch.from_numpy(z)[None],float(FS))[0].numpy()
                    ff,fm,fx=f(yf),f(xm),f(x); vis=v
                    acc(F,"C0 (solo zeri della maschera)",((fm-fx)[vis]**2).sum(),(fx[vis]**2).sum())
                    int_=np.stack([v[:,np.clip(np.arange(P)+o,0,P-1)] for o in (-2,-1,0,1,2)]).all(0)   # canale visibile su +-2 patch
                    acc(F,"C0, token senza bordi propri +-2",((fm-fx)[int_]**2).sum(),(fx[int_]**2).sum())
                    out={k:f(y) for k,y in ys.items()}
                    vf=v.astype(float)
                    for k in ("cand","fisso"): 
                        c=np.stack([contrasto(fm[...,d],vf,A,k) for d in range(64)],-1); out["tok_"+k]=fm+g*c
                    if w==0:
                        c=np.stack([contrasto(fx[...,d],np.ones_like(vf),A,"cand") for d in range(64)],-1)
                        comm=np.abs(fx+g*c-ff).max()/np.abs(ff).max()
                    for k,o in out.items():
                        acc(F,k,((o-ff)[vis]**2).sum(),(ff[vis]**2).sum()); acc(F,k+" int",((o-ff)[int_]**2).sum(),(ff[int_]**2).sum())
            r=lambda u:(u[0]/u[1])**.5
            print(f"tanh(a)={g:+.1f}  campioni visibili diversi dall'ingresso completo {dif/tot:.3f} (C0: 0);  RMS(diff)/RMS campioni:",{k:round(r(u),3) for k,u in S.items()})
            print("   RMS dell'uscita per numero di vicini (0..4):",[round(float((a/b)**.5),3) if b else None for a,b in rmsn]," ingresso 1")
            print("   uscite del banco lineare, token visibili:",{k:round(r(u),3) for k,u in F.items()},f" commutazione a ingresso completo {comm:.1e}",flush=True)
