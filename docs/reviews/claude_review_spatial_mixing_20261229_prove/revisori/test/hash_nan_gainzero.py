"""x*keep (C0) contro masked_fill (SPATIAL a gain 0): zeri con segno, NaN/inf nascosti e visibili. Candidato soltanto."""
from dataclasses import replace
import torch, wearusfm
print("import", wearusfm.__file__)
from test_spatial_mixing_integration import T100_G, _packed
from wearusfm.model.fm import WearUsFM
torch.manual_seed(0); base = WearUsFM(T100_G).eval()
torch.manual_seed(0); sp = WearUsFM(replace(T100_G, spatial_mixing=True)).eval()
def bits(a, b): return a.numpy().tobytes() == b.numpy().tobytes()
def seen(m, inp, vis):
    o = []; k = m.tokenizer.frontend.register_forward_pre_hook(lambda mod, a: o.append(a[0][0].clone()))
    with torch.no_grad(): e = m.encode(inp, vis)
    k.remove(); return e, o
inp = _packed(); vis = torch.rand(sum(inp.counts), 8, generator=torch.Generator().manual_seed(1)) > .5
vis[0, 0] = False; vis[0, 3] = True; vis[1, 3] = True
def report(tag, inp, vis):
    (a, oa), (b, ob) = seen(base, inp, vis), seen(sp, inp, vis)
    print(f"{tag}: ingresso al frontend uguale per valore={all(torch.equal(p.nan_to_num(9e9), q.nan_to_num(9e9)) for p, q in zip(oa, ob))} bit={all(bits(p, q) for p, q in zip(oa, ob))}"
          f" | segni-zero diversi={sum(int(((p == 0) & (q == 0) & (torch.signbit(p) != torch.signbit(q))).sum()) for p, q in zip(oa, ob))}"
          f" | local bit={bits(a.local, b.local)} z bit={bits(a.z, b.z)} | NaN al frontend C0={[int(p.isnan().sum()) for p in oa]} SPATIAL={[int(q.isnan().sum()) for q in ob]}"
          f" | canali con NaN C0={int(sum(p.isnan().any(1).sum() for p in oa))} SPATIAL={int(sum(q.isnan().any(1).sum() for q in ob))} | z finito C0={bool(a.z.isfinite().all())} SPATIAL={bool(b.z.isfinite().all())}")
report("pulito, mascherato", inp, vis); report("pulito, completo", inp, None)
def put(v, ch, t):
    s = [x.clone() for x in inp.signals]; s[0][ch, t] = v; return replace(inp, signals=s)
report("NaN in un campione NASCOSTO (canale 0, patch 0)", put(float("nan"), 0, 5), vis)
report("NaN in un campione VISIBILE (canale 0, patch 3)", put(float("nan"), 0, 160), vis)
report("NaN visibile, teacher", put(float("nan"), 0, 160), None)
report("inf visibile, teacher", put(float("inf"), 0, 160), None)
report("0 visibile esatto e -0.0", put(-0., 0, 160), vis)
qc = inp.qc_valid.clone(); qc[0] = False
report("NaN in canale scartato dal QC, teacher", replace(put(float("nan"), 0, 160), qc_valid=qc), None)
