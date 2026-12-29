"""Errore sul contrasto dell'anello con guadagni per canale di ampiezza nota: confronto fra sd del log 0,1/0,3 (s9) e il caso documentato per Hyser (circa 1,5x fra canali). Sola scala comune per sessione."""
import numpy as np
r=np.random.default_rng(42); T=8000
def err(rho,camp,n=300):
    q=[]
    for _ in range(n):
        X=np.sqrt(rho)*r.normal(size=(1,T))+np.sqrt(1-rho)*r.normal(size=(8,T)); lg=camp(); g=np.exp(lg)[:,None]
        c=lambda z:z-.5*(np.roll(z,1,0)+np.roll(z,-1,0)); q.append(((c(g*X)/g-c(X))**2).mean()/(c(X)**2).mean())
    return np.median(q)
casi={'sd log 0,1':lambda:.1*r.normal(size=8),'sd log 0,3':lambda:.3*r.normal(size=8),'uniforme in log su un fattore 1,5':lambda:r.uniform(0,np.log(1.5),8),'due valori estremi con rapporto 1,5':lambda:np.log(1.5)*r.integers(0,2,8)}
for k,f in casi.items():
    z=np.array([np.ptp(f()) for _ in range(4000)]); print(k,'| rapporto max/min mediano su 8 canali',round(float(np.exp(np.median(z))),2),'|',{rho:round(float(err(rho,f)),3) for rho in (.6,.9)})
