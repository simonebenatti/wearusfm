"""Modello piccolo su un anello sintetico: chi spinge il gain? ancore sole, posa sola, entrambe con i pesi della ricetta. GIOCATTOLO, non dati."""
import sys,time
from comune import *
from dataclasses import replace
from scipy import signal as sps
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.pose_head import latent_mean
from wearusfm.model.anchor_targets import anchor_targets
from wearusfm.training.jepa import JEPAConfig, jepa_losses, make_teacher
print(wearusfm.__file__)
FS=400.; P=40; T=400; B=6
CFG=FMConfig(dim=32,n_heads=4,k_latents=8,local_layers=1,backbone_layers=1,decoder_layers=1,muscle_dropout=0.,window_ms=100.,tokenizer_activation="gelu",
    pose_head=True,multiscale_anchor=True,spatial_mixing=True)
J=JEPAConfig(target="b",anchor_weight=.2,ema_momentum=.996,loss_per_window=True,jepa_weight=0.,pose_weight=1.)
m=dic(emg2pose.build_montage_metadata("u","s","left")); lay=CC.layout_from_montage(m); code=CC.anatomy_codes(m); comp=code.compartment_weights.argmax(1); st=CC.attention_sets(lay,8)
codes=codes_to_tensors(CC.pack_codes([code]*B)); sets=sets_to_tensors(CC.pack_attention_sets([st]*B)); qc=torch.ones(16*B,dtype=torch.bool)
class Finto:  # jepa_weight = 0: il teacher non entra nella perdita; si evita il suo costo
    def encode(self,inp,v): return type("E",(),{"local":None})()
    def decode(self,e,c,t,o): return torch.zeros(len(c),32)
def congela(mod):  # banco temporale fisso (kernel calcolati una volta): solo velocita'
    fe=mod.tokenizer.frontend; fe.requires_grad_(False); o=fe.kernels_at; C={}
    fe.kernels_at=lambda t,f: C.setdefault((f,len(t)),o(t,f).detach()) if (f,len(t)) not in C else C[(f,len(t))]
sos=sps.butter(4,[20,180],btype="bandpass",fs=FS,output="sos"); G=np.random.default_rng(99); W=G.normal(size=(8,20))/8**.5
th=np.arange(8)*2.+.5
def dati(rng,largh,cm):
    S=[];Y=[];V=[];AT=[]
    dd=np.abs(np.arange(16)[:,None]-th); dd=np.minimum(dd,16-dd); H=np.exp(-dd**2/(2*largh**2))
    for _ in range(B):
        u=np.cumsum(rng.normal(size=(8,14)),1)*.35+rng.normal(size=(8,1))*.8; le=np.stack([np.interp(np.arange(T),np.linspace(0,T,14),a) for a in u])
        n=sps.sosfilt(sos,rng.normal(size=(17,T+100)),axis=1)[:,100:]; n/=n.std()
        x=H@(np.exp(le)*n[:8])+cm*rng.exponential()*n[16]+.1*rng.normal(size=(16,T)); x=(x/1.5).astype(np.float32)
        S.append(torch.from_numpy(x)); Y.append((le.reshape(8,P,-1).mean(-1) if T%P==0 else np.stack([[le[k,p*10:(p+1)*10].mean() for p in range(P)] for k in range(8)])).T@W)
        V.append(MK.generate_mask(lay,comp,P,P,False,SPEC,rng)[0]); AT.append(anchor_targets(x,FS,200.,multiscale=True,rms_window_ms=100.,ms_fast_window_ms=125.))
    y=torch.from_numpy(np.stack(Y)).float()
    return ModelInputs(S,[FS]*B,codes,sets,[16]*B,qc),torch.from_numpy(np.concatenate(V)),AT,(y,torch.ones_like(y,dtype=torch.bool),torch.ones(B,20))
def anc(l): return sum(v for k,v in l.items() if k in("log_rms","log_env","band_shape") or (k.startswith("ms_") and v.ndim==0))
def prova(modo,largh,cm,seed,steps,mix=True):
    torch.manual_seed(seed); mod=WearUsFM(replace(CFG,spatial_mixing=mix)); tea=Finto(); congela(mod)
    gp=[p for k,p in mod.named_parameters() if "spatial_mixer" in k]; al=[p for k,p in mod.named_parameters() if "spatial_mixer" not in k and p.requires_grad]
    opt=torch.optim.AdamW([{"params":al,"lr":2e-3,"weight_decay":.05}]+([{"params":gp,"lr":5e-3,"weight_decay":0.}] if gp else [])); rng=np.random.default_rng([seed,1]); tr=[]
    for s in range(steps):
        inp,vis,at,pose=dati(rng,largh,cm); l=jepa_losses(mod,tea,inp,vis,J,anchor_targets=at,pose=pose)
        loss={"ancore":l["total"]-l["pose"],"posa":l["pose"],"ricetta":l["total"]}[modo]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(),1.); opt.step()
        if gp and (s+1)%(steps//4)==0: tr.append(round(float(torch.tanh(gp[0].detach()[0])),3))
    mod.eval(); r=np.zeros(4); rng=np.random.default_rng(12345)
    with torch.no_grad():
        for _ in range(12):
            inp,vis,at,pose=dati(rng,largh,cm); l=jepa_losses(mod,tea,inp,vis,J,anchor_targets=at,pose=pose); p=mod.pose_head(latent_mean(mod.encode(inp).z))
            r+=[float(l["total"]-l["pose"]),float(l["pose"]),float(((p-pose[0])**2).mean()),float((pose[0]**2).mean())]
    r/=12; return tr,r

if __name__=="__main__":
    import cProfile,pstats
    t=time.time(); print(prova("ricetta",1.,.5,0,20),f"{(time.time()-t)/32:.3f} s/passo")
