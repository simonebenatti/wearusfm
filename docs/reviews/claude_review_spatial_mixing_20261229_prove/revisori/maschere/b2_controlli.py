"""Lo studente non deve dipendere dai campioni nascosti con gain attivo: gradiente esatto, perturbazione, NaN; controlli positivi."""
from dataclasses import replace
from fractions import Fraction
from comune import *
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.local_encoder import sets_to_tensors
import wearusfm.model.fm as FM
print(wearusfm.__file__)
cfg=FMConfig(dim=32,n_heads=4,k_latents=8,local_layers=1,backbone_layers=2,decoder_layers=1,muscle_dropout=0.,window_ms=100.,
             tokenizer_activation="gelu",pose_head=True,multiscale_anchor=True,spatial_mixing=True)
torch.manual_seed(0); model=WearUsFM(cfg).eval()
def hidden_oracle(fs,n,vis):
    """campione t in patch p = floor(t/fs / 25 ms), aritmetica razionale; il resto finale non appartiene a nessuna patch"""
    p=np.array([int(Fraction(t)/Fraction(fs)*40) for t in range(n)]); P=n*40//fs
    h=np.zeros((vis.shape[0],n),bool); ok=p<P; h[:,ok]=~vis[:,p[ok]]; return torch.from_numpy(h)
def batch(fs,rng,tail,bad):
    ms=[dic(emg2pose.build_montage_metadata("u","s","left"),[not(bad and i in(3,9)) for i in range(16)]), virt((4,4))]
    if bad:
        for i in (5,10): ms[1]["groups"][0]["channels"][i]["qc_valid"]=False
    lay=[CC.layout_from_montage(m) for m in ms]; code=[CC.anatomy_codes(m) for m in ms]
    Ps=[60,44]; Pm=max(Ps); vis=[]
    for l,c,P in zip(lay,code,Ps): vis.append(MK.generate_mask(l,c.compartment_weights.argmax(1),P,Pm,False,SPEC,rng)[0])
    g=torch.Generator().manual_seed(int(rng.integers(2**31)))
    n=[int(np.ceil(P*fs/40)) + (int(fs*0.0125) if tail else 0) for P in Ps]
    sig=[torch.randn(16,k,generator=g) for k in n]
    # n potrebbe contenere un campione in piu' di una patch intera: il numero di patch resta P
    inp=ModelInputs(sig,[float(fs)]*2,codes_to_tensors(CC.pack_codes(code)),sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(l,8) for l in lay])),
        [16,16],torch.as_tensor(np.concatenate([l.qc_valid for l in lay])))
    hid=[hidden_oracle(fs,k,v[:, :P]) for k,v,P in zip(n,vis,Ps)]
    A=[adiacenza(l) for l in lay]
    return inp,torch.from_numpy(np.concatenate(vis)),hid,A,Ps
def grads(inp,vis,target):
    sig=[s.clone().requires_grad_() for s in inp.signals]
    enc=model.encode(replace(inp,signals=sig),vis)
    g=torch.Generator().manual_seed(1)
    if target=="z": out=(enc.z*torch.randn(enc.z.shape,generator=g)).sum()
    elif target=="zsum": out=enc.z.sum()
    else: out=(enc.local*torch.randn(enc.local.shape,generator=g))[inp.qc_valid].sum()
    return torch.autograd.grad(out,sig)
def run(label,gain,FS=(200,1000,2000,2048,1111),R=2):
    with torch.no_grad(): model.tokenizer.spatial_mixer.gain.fill_(gain)
    worst=0; pert=0; nan=0; n=0; pos=[]; hs=0; vn=0; qg=0
    for fs in FS:
        for tail in (False,True):
            for bad in (False,True):
                for r in range(R):
                    rng=np.random.default_rng([fs,tail,bad,r]); inp,vis,hid,A,Ps=batch(fs,rng,tail,bad)
                    for tgt in ("z","zsum","local"):
                        for k,(g,h) in enumerate(zip(grads(inp,vis,tgt),hid)):
                            q=inp.qc_valid[16*k:16*k+16]
                            worst=max(worst,float(g[h&q[:,None]].abs().max())); qg=max(qg,float(g[~q].abs().max()) if (~q).any() else 0)
                            if tgt=="z": pos.append(float(g[~h&q[:,None]].abs().mean()))
                    for k,h in enumerate(hid):
                        hs+=int(h.sum()); v=(~h)&inp.qc_valid[16*k:16*k+16,None]; vn+=int((v&((torch.from_numpy(A[k]).int()@h.int())>0)).sum())
                    with torch.no_grad():
                        ref=model.encode(inp,vis)
                        for mode in ("rumore1000","nan"):
                            s=[]
                            for k,(x,h) in enumerate(zip(inp.signals,hid)):
                                y=x.clone(); hh=h.clone(); hh|=~inp.qc_valid[16*k:16*k+16,None]  # anche i canali QC non validi
                                # il resto finale dei canali nascosti nell'ultima patch: vedi controllo a parte
                                y[hh]=float("nan") if mode=="nan" else y[hh]+1000*torch.randn(int(hh.sum())); s.append(y)
                            if mode=="nan":  # i canali QC non validi con NaN rompono gia' C0 (NaN nelle chiavi escluse): NaN solo sui nascosti validi
                                s=[torch.where(h&inp.qc_valid[16*k:16*k+16,None],torch.tensor(float("nan")),x) for k,(x,h) in enumerate(zip(inp.signals,hid))]
                            e=model.encode(replace(inp,signals=s),vis); q=inp.qc_valid
                            same=torch.equal(e.z,ref.z) and torch.equal(e.local[q],ref.local[q])
                            if mode=="nan": nan+=same
                            else: pert+=same
                    n+=1
    print(f"{label}: {n} batch impacchettati (anello 16 + griglia 4x4, 60 e 44 patch); campioni nascosti {hs}; visibili con vicino nascosto {vn}")
    print(f"  |gradiente| massimo sui campioni nascosti (z casuale, z.sum, local): {worst:.3e}; sui canali QC non validi: {qg:.3e}; media sui visibili: {np.mean(pos):.3e}")
    print(f"  uscite identiche bit per bit con rumore x1000 su nascosti e QC non validi: {pert}/{n}; con NaN sui nascosti: {nan}/{n}",flush=True)
run("candidato, gain -0,7",-0.7,(200,1000,1111),1)
# controllo positivo: mixing PRIMA dell'azzeramento (implementazione sbagliata) -> i test devono fallire
orig=WearUsFM._spatial_inputs
def rotto(self,inp,visible):
    full=orig(self,inp,None); return FM.zero_hidden_samples(full,inp.fs,visible,inp.counts,self.tokenizer.patch_s) if visible is not None else full
WearUsFM._spatial_inputs=rotto; run("CONTROLLO POSITIVO: mixing prima della maschera, gain 0,7",0.7,(200,1000),1); WearUsFM._spatial_inputs=orig
# C0 contro candidato sul vicino visibile: il token visibile del canale i vede ora i campioni VISIBILI di j (nuovo), mai i nascosti
rng=np.random.default_rng(5); inp,vis,hid,A,Ps=batch(1000,rng,False,False)
for gain in (0.,0.7):
    with torch.no_grad(): model.tokenizer.spatial_mixer.gain.fill_(gain)
    s=inp.signals[0].clone().requires_grad_(); sig=[s,inp.signals[1]]
    x=model._spatial_inputs(replace(inp,signals=sig),vis); f=model.tokenizer.frontend(x[0][None],1000.)[0]
    i,p=next((i,p) for i in range(16) for p in range(8,50) if vis[i,p] and not vis[(i+1)%16,p] and vis[(i+1)%16,p+3] and vis[(i-1)%16,p])
    g,=torch.autograd.grad((f[i,p]*torch.randn(64,dtype=f.dtype)).sum(),s)
    t=[k for k in range(1500) if g[:,k].abs().sum()>0]
    print(f"gain {gain}: token (canale {i}, patch {p}) dipende dai canali {torch.nonzero(g.abs().sum(1)).flatten().tolist()}, da {t[0]-p*25} a {t[-1]+1-(p+1)*25} ms rispetto alla patch; gradiente sui nascosti {float(g[hid[0]].abs().max()):.1e}")
# resto finale: campioni oltre l'ultima patch intera, in un canale nascosto nell'ultima patch
with torch.no_grad(): model.tokenizer.spatial_mixer.gain.fill_(0.7)
inp,vis,hid,A,Ps=batch(2000,np.random.default_rng(6),True,False); g=grads(inp,vis,"z")[0]; end=60*50
lasth=~vis[:16,59]; print("resto finale: gradiente sui canali nascosti nell'ultima patch",float(g[lasth][:,end:].abs().max()),"; sui canali visibili",float(g[~lasth][:,end:].abs().max()))
