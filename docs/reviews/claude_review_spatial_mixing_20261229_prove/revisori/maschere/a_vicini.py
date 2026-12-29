"""Vicini disponibili sui token visibili, maschere dal generatore vero della ricetta."""
import time
from comune import *
N={"hyser (4 griglie 8x8)":2000,"csl_hdemg (griglia)":2000}
print(wearusfm.__file__); print("spec",SPEC)
for name,m in montaggi().items():
    lay=CC.layout_from_montage(m); comp=CC.anatomy_codes(m).compartment_weights.argmax(1); A=adiacenza(lay).astype(int)
    deg=A.sum(1); met=deg>0; rng=np.random.default_rng(20261229); t=time.time(); n=N.get(name,3000)
    H=np.zeros((5,5),dtype=np.int64); kinds=np.zeros(6); att=np.zeros(6); hid=[]; per_len={}
    ch2=np.zeros(8); # conteggi token visibili metrici: tot, bordo nuovo +-2, bordo nuovo +-6, bordo proprio +-2, bordo proprio +-6, pieno, zero
    ponly=np.zeros(2)
    for it in range(n):
        P=int(rng.integers(40,161)); v,k=MK.generate_mask(lay,comp,P,P,False,SPEC,rng)
        hid.append((~v).mean()); 
        for q in range(1,6): kinds[q]+=(k==q).sum()
        nb=A@v.astype(int); vm=v&met[:,None]
        for d in np.unique(deg[met]):
            s=vm&(deg==d)[:,None]; H[d]+=np.bincount(nb[s],minlength=5)
        full=(nb==deg[:,None])&vm; b="40-79" if P<80 else "80-119" if P<120 else "120-160"
        a=per_len.setdefault(b,[0,0]); a[0]+=full.sum(); a[1]+=vm.sum()
        for q in range(1,6): att[q]+=((A@(k==q).astype(int))*vm).sum()
        # cambi dell'operatore nel supporto: disponibilita' di un vicino che cambia entro +-r patch (solo dove il canale stesso e' visibile)
        chg=np.zeros((lay.n_channels,P-1),bool)
        dv=v[:,1:]!=v[:,:-1]
        chg=((A@dv.astype(int))>0)&v[:,1:]&v[:,:-1]   # bordo nuovo: canale visibile ai due lati, un vicino cambia
        def near(e,r):
            c=np.concatenate([np.zeros((e.shape[0],1),int),np.cumsum(e,1)],1); p=np.arange(P)
            return (c[:,np.clip(p+r,0,P-1)]-c[:,np.clip(p-r,0,P-1)])>0
        # limiti patch p-r..p+r: i bordi interni sono e[p-r .. p+r-1]
        n2,n6,o2,o6=near(chg,2)&vm,near(chg,6)&vm,near(dv,2)&vm,near(dv,6)&vm
        ch2+=[vm.sum(),n2.sum(),n6.sum(),o2.sum(),o6.sum(),(n2&~o2).sum(),(n6&~o6).sum(),0]
    print(f"\n### {name}: C={lay.n_channels}, canali con vicini a passo 1: {met.sum()}, {n} maschere, 40-160 patch, {time.time()-t:.0f} s")
    print(f"token nascosti {np.mean(hid):.3f}; quote dei tipi sui nascosti:",{MK.KIND_NAMES[q]:round(kinds[q]/kinds.sum(),3) for q in (1,2,3,5)})
    if not met.any(): print("nessun vicino a passo 1: il filtro e' l'identita'"); continue
    tot=H.sum()
    print("grado in valutazione -> quota dei canali:",{int(d):round(float((deg[met]==d).mean()),3) for d in np.unique(deg[met])})
    print("vicini disponibili nel training, token visibili (0..4):",np.round(H.sum(0)/tot,4))
    for d in range(1,5):
        if H[d].sum(): print(f"  canali con {d} vicini:",np.round(H[d]/H[d].sum(),4))
    full=sum(H[d][d] for d in range(5)); print(f"tutti i vicini: {full/tot:.4f}   operatore diverso dalla valutazione: {1-full/tot:.4f}   nessun vicino: {H[:,0].sum()/tot:.4f}")
    print("tutti i vicini per lunghezza:",{b:round(a[0]/a[1],4) for b,a in sorted(per_len.items())})
    print("tipo della maschera che nasconde il vicino mancante:",{MK.KIND_NAMES[q]:round(att[q]/att.sum(),3) for q in (1,2,3,5)})
    x=ch2/ch2[0]
    print(f"bordo d'operatore (vicino che entra/esce) entro il supporto nominale 100 ms (+-2 patch): {x[1]:.3f}; entro 300 ms (+-6): {x[2]:.3f}")
    print(f"bordo proprio (zeri di C0) entro +-2: {x[3]:.3f}; +-6: {x[4]:.3f};  SOLO bordo nuovo, nessun bordo proprio: +-2 {x[5]:.3f}; +-6 {x[6]:.3f}",flush=True)
