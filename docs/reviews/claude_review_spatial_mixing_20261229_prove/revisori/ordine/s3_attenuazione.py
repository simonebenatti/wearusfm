"""Quanto resta della modifica del filtro lungo la catena: segnale, frontend, GELU, proiezione, token+identita'. 30M all'inizializzazione, segnali sintetici."""
from comune import *
torch.manual_seed(0); m=WearUsFM(fmcfg(spatial_mixing=True)).eval(); T=m.tokenizer
rel=lambda a,b:float((a-b).norm()/b.norm()); g=torch.nn.functional.gelu
print('fe_gain',float(T.fe_gain))
with torch.no_grad():
  for rho in (0.,.6,.9):
    inp,_,_=ingressi(('emg2pose',),(2000.,),1.,rho); x=inp.signals[0]
    def cat(t):
      T.spatial_mixer.gain.fill_(np.arctanh(t)); y=m._spatial_inputs(inp,None)[0]; f=(T.frontend(y[None],2000.)[0]*T.fe_gain).float(); a=g(f); p=T.proj(a); e=p+m.identity(inp.codes)[:,None]; z=m.encode(inp).z
      return y,f,a,p,e,z
    b=cat(0.)
    for t in (.02,.1,.3,.76,-.3): print(f'rho={rho} t={t:+.2f} variazione relativa: '+' '.join(f'{n}={rel(u,v):.4f}' for n,u,v in zip(('segnale','frontend','gelu','proj','token+id','latenti z'),cat(t),b)))
