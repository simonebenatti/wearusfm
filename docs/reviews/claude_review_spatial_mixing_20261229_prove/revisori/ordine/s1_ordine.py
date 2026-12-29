"""Ordine effettivo delle chiamate in encode, studente (maschera) e teacher (visible=None); dtype sotto autocast bf16 CPU."""
from comune import *
import wearusfm.model.fm as FM, wearusfm.model.patch_tokens as PT
torch.manual_seed(0); m=WearUsFM(fmcfg(**PICC,spatial_mixing=True)).eval(); m.tokenizer.spatial_mixer.gain.data.fill_(.5)
inp,_,_=ingressi(); P=40; vis=torch.rand(sum(inp.counts),P)>.5
ev=[]
def h(nome): return lambda mod,a,o: ev.append((nome,str(a[0].dtype) if torch.is_tensor(a[0]) else type(a[0]).__name__,str(o.dtype) if torch.is_tensor(o) else str(o[0].dtype)))
for n,mod in (('SpatialMixer',m.tokenizer.spatial_mixer),('frontend',m.tokenizer.frontend),('proj',m.tokenizer.proj),('identity',m.identity),('local',m.local),('pool',m.pool),('backbone',m.backbone)): mod.register_forward_hook(h(n))
o=FM._sample_mask; FM._sample_mask=lambda *a:(ev.append(('_sample_mask','','')),o(*a))[1]
g=torch.nn.functional.gelu
def gg(x,*a,**k): ev.append(('gelu',str(x.dtype),'')); return g(x,*a,**k)
torch.nn.functional.gelu=gg
for nome,v in (('studente',vis),('teacher',None)):
  for amp in (False,True):
    ev.clear()
    with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp): m.encode(inp,v)
    print(nome,'autocast bf16' if amp else 'fp32'); print('   '+'\n   '.join(' '.join(e) for e in ev[:ev.index(next(e for e in ev if e[0]=='local'))+1] if e[0]!='gelu' or 1))
# mixer sotto autocast: identico bit per bit?
x=inp.signals[0]; av=torch.ones_like(x,dtype=torch.bool); mx=m.tokenizer.spatial_mixer
a=mx(x,av,inp.sets,0)
with torch.autocast('cpu',dtype=torch.bfloat16): b=mx(x,av,inp.sets,0)
print('mixer: dtype',a.dtype,b.dtype,'identici',torch.equal(a,b))
