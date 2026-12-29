"""y=(1+t)x-t m. Risposta ai modi dell'anello, rapporto r, quote di varianza, correlazione con la laplaciana pura."""
import numpy as np
r=np.random.default_rng(0); T=200000
print('t   r=-t/(1+t)'); [print(f'{t:+.3f} {-t/(1+t):+.3f}') for t in (-.999,-.9,-.5,-.1,.1,.3,.5,.9,.999)]
print('modi di un anello da 16 (k=0 comune, 8 alternato): H(k)=1+t(1-cos(2 pi k/16)); laplaciana 1-cos')
for t in (-.9,-.5,.1,.3,.5,.9,1.): print(f't={t:+.1f}',' '.join(f'{1+t*(1-np.cos(2*np.pi*k/16)):+.2f}' for k in range(9)))
print('laplac ',' '.join(f'{1-np.cos(2*np.pi*k/16):+.2f}' for k in range(9)))
print('\nmodello A (tutti i canali con la stessa correlazione rho); K vicini. S = simulato, F = formula')
print('K rho t | var(y)/var(x) | quota t^2 var(c)/var(y) | corr(y,c) S | F | corr(y,x) S')
for K in (2,4):
  for rho in (0,.3,.6,.9):
    com=r.normal(size=T); z=np.sqrt(rho)*com+np.sqrt(1-rho)*r.normal(size=(K+1,T)); x=z[0]; c=x-z[1:].mean(0)
    vc=(1-rho)*(1+1/K); cov=1-rho
    print(f'  K={K} rho={rho} corr(x,c)={np.corrcoef(x,c)[0,1]:.3f}')
    for t in (.1,.3,.5,.9):
      y=x+t*c; vy=1+2*t*cov+t*t*vc; F=(cov+t*vc)/np.sqrt(vy*vc)
      print(f'K={K} rho={rho} t={t} | {y.var()/x.var():.3f} | {t*t*c.var()/y.var():.4f} | {np.corrcoef(y,c)[0,1]:.3f} | {F:.3f} | {np.corrcoef(y,x)[0,1]:.3f}')
print('\nmodello B (anello da 16, correlazione rho^distanza)')
d=np.abs(np.arange(16)[:,None]-np.arange(16)); d=np.minimum(d,16-d)
for rho in (0,.3,.6,.9):
  C=np.where(d==0,1.,float(rho)**d); w,V=np.linalg.eigh(C); X=V@(np.sqrt(np.clip(w,0,None))[:,None]*r.normal(size=(16,T//4))); c=X-.5*(np.roll(X,1,0)+np.roll(X,-1,0))
  print(f'rho={rho} corr(x,c)={np.corrcoef(X.ravel(),c.ravel())[0,1]:.3f} '+' '.join(f't={t}: quota={t*t*c.var()/(X+t*c).var():.4f} corr={np.corrcoef((X+t*c).ravel(),c.ravel())[0,1]:.3f};' for t in (.1,.3,.5,.9)))
