"""Mixing prima del frontend contro mixing delle uscite del frontend, con e senza maschera; confronto anche dopo GELU."""
from comune import *
torch.manual_seed(0); m=WearUsFM(fmcfg(**PICC,spatial_mixing=True)).eval(); T=m.tokenizer; mx=T.spatial_mixer
rel=lambda a,b:float((a-b).norm()/b.norm())
with torch.no_grad():
  for t in (.1,.5,.9,-.5):
    mx.gain.fill_(np.arctanh(t)); 
    for q,fs in (('emg2pose',2000.),('capgmyo',1000.),('emg2pose',2048.)):
      inp,_,_=ingressi((q,),(fs,)); x=inp.signals[0]; av=torch.ones_like(x,dtype=torch.bool); P=40
      def F(z): return T.frontend(z[None],fs)[0]*T.fe_gain
      f0=F(x); prima=F(m._spatial_inputs(inp,None)[0])
      idx=inp.sets
      ff=f0.reshape(len(x),-1); dopo=mx(ff,torch.ones_like(ff,dtype=torch.bool),inp.sets,0).reshape(f0.shape)
      g=torch.nn.functional.gelu; dopo_gelu=mx(g(f0).reshape(len(x),-1),torch.ones_like(ff,dtype=torch.bool),inp.sets,0).reshape(f0.shape)
      gen=torch.Generator().manual_seed(1); vis=torch.rand(len(x),P//4,generator=gen).gt(.5).repeat_interleave(4,1)  # blocchi di 100 ms
      # con maschera: prima = codice; dopo = frontend dei segnali azzerati, poi mixing sui token con disponibilita' a livello di token
      pm=F(m._spatial_inputs(inp,vis)[0]); from wearusfm.model.fm import zero_hidden_samples
      fz=F(zero_hidden_samples([x],[fs],vis,[len(x)],T.patch_s)[0]); av2=vis[...,None].expand_as(fz).reshape(len(x),-1)
      dm=mx(fz.reshape(len(x),-1),av2,inp.sets,0).reshape(fz.shape)
      print(f'{q} fs={fs:.0f} t={t:+.1f}: senza maschera |prima-dopo|/|dopo|={rel(prima,dopo):.1e}; effetto del filtro |prima-x|/|x|={rel(prima,f0):.3f}; '
            f'GELU(mix) contro mix(GELU)={rel(g(prima),dopo_gelu):.3f}; con maschera, token visibili: {rel(pm[vis],dm[vis]):.3f}, effetto del filtro {rel(pm[vis],fz[vis]):.3f}')
