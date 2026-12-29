"""Vicini usati quando lo studente e' mascherato: generatore di maschere vero, specifica della ricetta, griglie intere (senza virtuali)."""
from comune import *
from wearusfm.training import masking as MK
from wearusfm.data.pretraining_manifest import RVQ_ON
mk = CFG["loader"]["mask"]; mk = {k: tuple(v) if isinstance(v, list) else v for k, v in mk.items()}; SPEC = MK.MaskSpec(**mk)
rng = np.random.default_rng(5)
print("Quote sui token visibili dei canali con geometria e QC valido, finestre 40-160 patch; rvq_on come nel codice del loader (row['rvq'] == 'on', da RVQ_ON)")
print(f"{'dataset':13s}|{'variante':26s}|rvq| nascosti|di cui slab| 0 vicini|1+ vicini| vicini medi (senza maschera)")
visti = set()
for ds, var, m in varianti():
    lay, a = aset(m); f = fisici(lay); geo = np.array([len(s) > 0 for s in f])
    if not geo.any(): continue
    comp = cc.anatomy_codes(m).compartment_weights.argmax(1); n = lay.n_channels; A = np.zeros((n, n))
    for i, s in enumerate(f): A[i, list(s)] = 1
    on = ds in RVQ_ON; H = S = V0 = V = NB = T = 0
    for _ in range(300 if n <= 32 else 40):
        P = int(rng.integers(40, 161)); vis, kind = MK.generate_mask(lay, comp, P, P, on, SPEC, rng)
        q = lay.qc_valid; H += (~vis[q]).sum(); S += (kind[q] == MK.SLAB).sum(); T += vis[q].size
        k = A @ (vis & q[:, None]); sel = vis & geo[:, None]; V += sel.sum(); V0 += (k[sel] == 0).sum(); NB += k[sel].sum()
    print(f"{ds:13s}|{var:26s}|{'on ' if on else 'off'}|{100*H/T:7.1f}% |{100*S/H:9.1f}% |{100*V0/V:7.1f}% |{100*(1-V0/V):7.1f}% | {NB/V:.2f} ({np.mean([len(s) for s in f if s]):.2f})")
