"""Oracolo mio: vicini letti dal dizionario del montaggio (angoli/righe/colonne), senza ChannelLayout ne' attention_sets. + peso degli anelli nel gradiente."""
import sys; sys.path.insert(0, "/Users/simonebenatti/wearusfm_local/review_spatial_20261229/geometria")
from comune import *
from dataclasses import replace
from wearusfm.data import virtual_montage as VM
print(wearusfm.__file__)
def mio(m):
    out=[]; o=0
    for g in m["groups"]:
        ch=g["channels"]; s=[c["sensor_coords"] for c in ch]; q=[c["qc_valid"] for c in ch]; n=len(ch)
        for i in range(n):
            nb=set()
            if q[i] and g["topology"]=="ring":
                gap=lambda a,b:min((a-b)%360,(b-a)%360)
                A=[c["ring_angle_deg"] for c in s]; p=min(gap(A[a],A[b]) for a in range(n) for b in range(n) if a!=b)
                nb={o+j for j in range(n) if j!=i and q[j] and abs(gap(A[i],A[j])-p)<1e-6}
            elif q[i] and g["topology"].startswith("grid"):
                nb={o+j for j in range(n) if q[j] and sorted((abs(s[i]["grid_row"]-s[j]["grid_row"]),abs(s[i]["grid_col"]-s[j]["grid_col"])))==[0,1]}
            out.append(nb)
        o+=n
    return out
def atteso(nb,g):
    n=len(nb); W=np.eye(n)
    for i,v in enumerate(nb):
        if v: W[i,i]+=g; W[i,list(v)]-=g/len(v)
    return W
nv=0
for ds,v,m in varianti():
    lay,a=aset(m); t=sets_to_tensors(cc.pack_attention_sets([a])); W=matrice(t,0,lay.n_channels); assert np.allclose(W,atteso(mio(m),.5),atol=1e-12),(ds,v); nv+=1
print("varianti:",nv,"dataset:",len({d for d,_,_ in varianti()}),"matrici W = oracolo dal dizionario: OK")
c=CFG["loader"]["virtual"]; SP=VM.VirtualSpec(p=1.,p_bipolar=.5,shapes=tuple(map(tuple,c["shapes"])),strides=(1,2)); rng=np.random.default_rng(77); N={}
M={d:m for d,_,m in varianti()}
for ds in ("hyser","csl_hdemg"):
    sp=replace(SP,p_bipolar=0.) if ds=="csl_hdemg" else SP; n=lay=cc.layout_from_montage(M[ds]).n_channels
    for k in range(3000):
        qc=rng.random(n)>rng.choice([0,.1,.3]); x=VM.draw(M[ds],qc,sp,rng); nb=mio(x.montage); key=(ds,x.kind,x.stride); z=N.setdefault(key,[0,0]); z[0]+=1; z[1]+=any(nb)
        if k<400:
            _,a=aset(x.montage); W=matrice(sets_to_tensors(cc.pack_attention_sets([a])),0,len(nb)); assert np.allclose(W,atteso(nb,.5),atol=1e-12)
print("virtuali con QC casuale {(dataset,tipo,passo):[estratti, con almeno un vicino]}:",N)
print("\nPeso nel gradiente del coefficiente d'anello: dy/da(0) = contrasto; somma per finestra-canale RMS^2 pesata con le quote")
q=QUOTE; quote={16:q["emg2pose"]+q["emg2qwerty"], 8:q["putemg"]+q["ninapro_db5"]+q["ninapro_db8"]*10/12+sum(q[f"ninapro_db{i}"] for i in (2,3,4,6,7))+q["grabmyo"]+q["ninapro_db10"]*24/36}
print("  quota finestre anelli 16:",round(quote[16],4)," con anello da 8 (anche insieme a 6 o 4):",round(quote[8],4))
for m in (0,1,2,3): 
    k={n:1-np.cos(2*np.pi*m/n) for n in (16,8)}; print(f"  armonica {m}: contrasto 16={k[16]:.3f} 8={k[8]:.3f}; quota x contrasto: 16={quote[16]*k[16]:.4f} 8={quote[8]*k[8]:.4f}")
print("  canali indipendenti: contrasto RMS uguale (sqrt(1.5)) per 16 e 8: quota 16 =",round(quote[16]/(quote[16]+quote[8]),3))
