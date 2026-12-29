"""Mutante 33 (all invece di any): sugli insiemi IMPACCHETTATI, con riempimento a -1, cambia il risultato? + coda e finestre del loader + canale quasi muto."""
import copy, math, sys
sys.path.insert(0,"/Users/simonebenatti/wearusfm_local/review_spatial_20261229/geometria")
from comune import *
from wearusfm.data import virtual_montage as VM
M={d:m for d,_,m in varianti()}; rng=np.random.default_rng(3); sp=VM.VirtualSpec(p=1.,p_bipolar=0.,shapes=((4,4),),strides=(1,))
for buoni in (2,3,4,5,6,8):
    solo=pac=canali=0
    for _ in range(200):
        qc=np.ones(256,bool); x=VM.draw(M["hyser"],qc,sp,rng); m=copy.deepcopy(x.montage); ok=set(rng.permutation(16)[:buoni].tolist())
        for i,c in enumerate(m["groups"][0]["channels"]): c["qc_valid"]=i in ok
        a=aset(m)[1]; e=aset(M["emg2pose"])[1]
        def diversi(t,off):
            k=t["pair_type"][off:off+16,1:5]; d=t["dist"][off:off+16,1:5]; g=k==cc.PAIR_GRID; u=(g&((d-1).abs()<=1e-5)).any(1)
            return int((u&g.any(1)&~g.all(1)).sum())
        s=diversi(sets_to_tensors(cc.pack_attention_sets([a])),0); p=diversi(sets_to_tensors(cc.pack_attention_sets([e,a])),16)
        solo+=s>0; pac+=p>0
    print(f"griglia 4x4 con {buoni} canali validi: montaggi (su 200) in cui any != all con vicini usati: da solo {solo}, impacchettato con un anello da 16 {pac}")
t=sets_to_tensors(cc.pack_attention_sets([aset(M["putemg"])[1]]))
for g in (.5,-.5):
    W=matrice(t,0,24,g=(g,g))[:8,:8]; x=np.ones(8); x[3]=.05; print(f"canale 3 al 5%, tanh(a)={g}: {(W@x).round(4).tolist()}")
