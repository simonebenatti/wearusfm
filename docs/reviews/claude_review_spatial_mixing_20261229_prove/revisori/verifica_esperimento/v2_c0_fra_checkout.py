"""C0 (ricetta vera, 30M, spatial_mixing assente) eseguito su tre codici: deploy usato da C0, base, candidato. Stampa le impronte."""
import sys, json, hashlib, torch, numpy as np, wearusfm
torch.set_num_threads(1); print("#", wearusfm.__file__, file=sys.stderr); assert wearusfm.__file__.startswith(sys.argv[1])
from dataclasses import replace, fields
from wearusfm.model.fm import WearUsFM, FMConfig, ModelInputs
from wearusfm.model import channel_codes as cc
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.training.contrastive_objectives import attach_contrastive_head
from wearusfm.ingest import emg2pose, capgmyo, camargo
from wearusfm.ingest.common import montage_to_dict
raw=json.load(open("/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt/results/infra/spatial_mixing_20261227/config_49046.json"))["model"]
raw.pop("spatial_mixing"); raw["spectral_branches"]=(); cfg=FMConfig(**raw)
h=lambda ts: hashlib.sha256(b"".join(t.detach().contiguous().numpy().tobytes() for t in ts)).hexdigest()[:24]
torch.manual_seed(0); m=attach_contrastive_head(WearUsFM(cfg)); m.train(); print("inizializzazione",h(m.state_dict().values()),len(m.state_dict()))
sig,fs,cn,an,at,qc=[],[],[],[],[],[]; g=torch.Generator().manual_seed(5)
for mt,f,T in ((emg2pose.build_montage_metadata("s","s","left"),2000.,2013),(capgmyo.build_montage_metadata(1),1000.,900),(camargo.build_montage_metadata(1,"d"),1000.,1000)):
    ok=[True]*mt.n_channels; ok[3]=False; d=montage_to_dict(mt,ok); l=cc.layout_from_montage(d)
    sig.append(torch.randn(mt.n_channels,T,generator=g)); fs.append(f); cn.append(mt.n_channels); an.append(cc.anatomy_codes(d)); at.append(cc.attention_sets(l,8)); qc.append(torch.as_tensor(l.qc_valid))
inp=ModelInputs(sig,fs,codes_to_tensors(cc.pack_codes(an)),sets_to_tensors(cc.pack_attention_sets(at)),cn,torch.cat(qc))
vis=torch.rand(sum(cn),m.n_patches(inp),generator=g)>.5
for nome,v in (("completo",None),("mascherato",vis)):
    torch.manual_seed(11); e=m.encode(inp,v); print(nome,"z",h([e.z]),"local",h([e.local]))
m.zero_grad(); e.z.pow(2).mean().backward(); gr=[p.grad for p in m.parameters() if p.grad is not None]; print("gradienti",len(gr),h(gr))
