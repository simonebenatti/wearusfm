"""Gradini introdotti dal cambio di operatore dentro la finestra; confronto con i gradini a zero gia' presenti in C0. Anello 16, fs 2000."""
from comune import *
from scipy import signal as sps
from wearusfm.model.spatial_mixing import SpatialMixer
from wearusfm.model.local_encoder import sets_to_tensors
print(wearusfm.__file__)
FS=2000; m=montaggi()["emg2pose (anello 16)"]; lay=CC.layout_from_montage(m); comp=CC.anatomy_codes(m).compartment_weights.argmax(1)
A=adiacenza(lay).astype(float); sets=sets_to_tensors(CC.attention_sets(lay,8)); mx=SpatialMixer().double(); mx.requires_grad_(False)
sos=sps.butter(8,[20,450],btype="bandpass",fs=FS,output="sos")
for rho in (.3,.7):
    d=np.minimum(np.arange(16),16-np.arange(16)); K=rho**d[(np.arange(16)[:,None]-np.arange(16))%16].astype(float); L=np.linalg.cholesky(K)
    for g in (.1,.3,.7):
        mx.gain.fill_(float(np.arctanh(g))); rng=np.random.default_rng(3); own=[];new={};hf={"ingresso completo filtrato":[],"C0 mascherato, canali sempre visibili":[],"candidato mascherato, canali sempre visibili":[],"C0 mascherato, canali con zeri propri":[]}; ampia=[0,0]
        for _ in range(40):
            v,_k=MK.generate_mask(lay,comp,160,160,False,SPEC,rng); av=np.repeat(v,50,1); x=L@sps.sosfiltfilt(sos,rng.normal(size=(16,8400)),axis=1)[:,200:-200]; x/=x.std(); xm=x*av
            f=lambda a:mx(torch.from_numpy(x*a),torch.from_numpy(a),sets,0).numpy()
            y=f(av)
            n=A@av
            for p in range(1,160):
                t=p*50; a0,a1=av[:,t-1],av[:,t]
                if (a0==a1).all(): continue
                dva=np.repeat(a0[:,None],8000,1); y0=(x[:,t]*a0)+g*((A@a0)*x[:,t]-A@(x[:,t]*a0))/np.maximum(A@a0,1)*a0
                for i in range(16):
                    if a0[i]!=a1[i]: own.append(x[i,t]**2)
                    elif a0[i] and n[i,t]!=n[i,t-1]: new.setdefault((int(min(n[i,t],n[i,t-1])),int(max(n[i,t],n[i,t-1]))),[]).append((y[i,t]-y0[i])**2)
            av2=av.copy(); av2[[0,8]]=True; ch=[0,8]  # due canali lontani resi sempre visibili, i vicini tengono le maschere vere
            def e(z): F=np.abs(np.fft.rfft(z*np.hanning(8000)))**2; q=np.fft.rfftfreq(8000,1/FS); return F[:,q>600].sum(),F.sum()
            tutti=np.ones_like(av)
            hf["ingresso completo filtrato"].append(e(f(tutti)[ch])); hf["C0 mascherato, canali sempre visibili"].append(e(x[ch])); hf["candidato mascherato, canali sempre visibili"].append(e(f(av2)[ch]))
            hf["C0 mascherato, canali con zeri propri"].append(e(xm[ch]))
        print(f"\nrho {rho}, tanh(a) {g}: gradino di C0 al bordo proprio (x->0) RMS {np.mean(own)**.5:.3f} su {len(own)} bordi")
        print("  gradini nuovi, canale visibile e vicino che entra/esce (min vicini, max vicini): RMS",{k:(round(float(np.mean(u)**.5),3),len(u)) for k,u in sorted(new.items())})
        print("  quota d'energia sopra 600 Hz (segnale limitato a 450):",{k:f"{np.sum(np.array(u)[:,0])/np.sum(np.array(u)[:,1]):.1e}" for k,u in hf.items() if u},flush=True)
