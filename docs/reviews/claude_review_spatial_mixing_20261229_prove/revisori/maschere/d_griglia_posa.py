"""Il gain delle griglie riceve gradiente dalla posa? Batch misto anello (con posa) + griglia 4x4 (senza posa), perdite vere con i pesi della ricetta."""
import d_incentivi as I
from d_incentivi import *
rng=np.random.default_rng(4); ms=[I.m,virt((4,4))]; L=[CC.layout_from_montage(a) for a in ms]; K=[CC.anatomy_codes(a) for a in ms]
torch.manual_seed(0); mod=WearUsFM(I.CFG); torch.nn.init.normal_(mod.pose_head.out.weight,0,.1)
x=[rng.normal(size=(16,T)).astype(np.float32) for _ in ms]
inp=ModelInputs([torch.from_numpy(a) for a in x],[FS]*2,codes_to_tensors(CC.pack_codes(K)),sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(l,8) for l in L])),[16,16],torch.ones(32,dtype=torch.bool))
vis=torch.from_numpy(np.concatenate([MK.generate_mask(l,k.compartment_weights.argmax(1),P,P,False,SPEC,rng)[0] for l,k in zip(L,K)]))
at=[anchor_targets(a,FS,200.,multiscale=True,rms_window_ms=100.,ms_fast_window_ms=125.) for a in x]
y=torch.randn(2,P,20); val=torch.ones(2,P,20,dtype=torch.bool); val[1]=False
l=jepa_losses(mod,make_teacher(mod),inp,vis,J,anchor_targets=at,pose=(y,val,torch.ones(2,20))); g=mod.tokenizer.spatial_mixer.gain
for n,v in (("posa",l["pose"]),("ancore x0,2",l["total"]-l["pose"])): print(n,"gradiente su gain [anello, griglia]:",torch.autograd.grad(v,g,retain_graph=True)[0].tolist())
