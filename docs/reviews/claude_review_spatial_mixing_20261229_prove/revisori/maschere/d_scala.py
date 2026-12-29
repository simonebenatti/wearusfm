"""Controllo: al posto del contrasto una semplice scala y = x (1 + tanh a), stesso parametro e stesso lr. Se cresce uguale, il gain del filtro puo' crescere anche solo come ampiezza."""
import d_incentivi as I, torch
from wearusfm.model.spatial_mixing import SpatialMixer
SpatialMixer.forward=lambda self,x,available,sets,offset: x*(1+torch.tanh(self.gain[0]).to(x.dtype))
for q in ("ancore","ricetta"):
    for s in (0,1,2):
        tr,r=I.prova(q,1.,.5,s,650); print("SOLA SCALA",q,"seme",s,tr,r.round(3),flush=True)
