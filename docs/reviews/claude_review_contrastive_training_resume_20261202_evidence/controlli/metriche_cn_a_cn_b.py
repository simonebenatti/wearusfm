# Confronto delle metriche registrate di CN_A e CN_B (checkpoint finali identici byte per byte): quali campi differiscono?
import json, sys, pathlib, collections
A = pathlib.Path(sys.argv[1])
def rows(p): return [json.loads(l) for l in p.read_text().splitlines()]
RA, RB = rows(A / "reloads_execution_20261121/CN_A/metrics.jsonl"), rows(A / "reloads_execution_20261121/CN_B/metrics.jsonl")
TIME = ("t_data_s", "t_step_s", "t_data_s_mean")
compared = different = 0
names = collections.Counter()
grad = ("grad_norm", "grad_clip_factor", "contrast_projector_grad_norm", "contrast_global_grad_base", "contrast_global_grad_nce",
        "contrast_global_grad_rnc", "contrast_global_cos_nce_base", "contrast_global_cos_rnc_base")
grad_diff = 0
for x, y in zip(RA, RB, strict=True):
    assert x["step"] == y["step"]
    for k in sorted(set(x) | set(y)):
        if k in TIME: continue
        compared += 1
        if x.get(k) != y.get(k):
            different += 1; names[k] += 1
            grad_diff += k in grad
print("passi:", len(RA), "da", RA[0]["step"], "a", RA[-1]["step"])
print("valori confrontati (esclusi i tempi):", compared, "| diversi:", different, "| di cui campi di gradiente:", grad_diff)
print("campi diversi piu' frequenti:", names.most_common(12))
