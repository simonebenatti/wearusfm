# Sola lettura, sul login. Scorre metrics.jsonl del recupero (474339) e del tentativo fallito (110748), copie su WORK.
# stdout: TSV dei tempi del recupero dal passo 19.619. stderr: JSON con impronte e confronto dei record comuni, tempi esclusi.
import hashlib, json, math, sys
A = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/"
NUOVO = A + "contrastive-c0-recovery-20261226/C0/39237/metrics.jsonl"
VECCHIO = A + "contrastive-extension-20261216/C0/39237/metrics.jsonl"
START = 19618
def piatto(r, pre=""):
    for k, v in r.items():
        if isinstance(v, dict):
            yield from piatto(v, pre + k + ".")
        else:
            yield pre + k, v
def tempo(k):
    f = k.split(".")[-1]
    return f.startswith("t_") or f.endswith("_s") or "elapsed" in f or "time" in f or "mem" in f or f.endswith("_gib")
def righe(p):
    h = hashlib.sha256(); n = 0
    with open(p, "rb") as f:
        for line in f:
            h.update(line); n += 1
            if n > START:
                yield n, line, h
    yield None, None, h
out = sys.stdout
out.write("step\tt_data_s\tt_data_s_mean\tt_step_s\twindows\tskipped_sessions\tn_byte\n")
g1, g2 = righe(NUOVO), righe(VECCHIO)
uguali = confrontati = 0; primo = None; chiavi = {}; escluse = set(); viste = set(); prefisso = {}; ultimi = {}
fine2 = False
for n, line, h in g1:
    if n is None:
        ultimi["sha256_nuovo"] = h.hexdigest(); break
    r = json.loads(line)
    out.write("%d\t%r\t%r\t%r\t%r\t%r\t%d\n" % (r["step"], r["t_data_s"], r.get("t_data_s_mean"), r["t_step_s"], r["windows"], r["skipped_sessions"], len(line)))
    ultimi["ultimo_passo_nuovo"] = r["step"]
    if fine2:
        continue
    m, l2, h2 = next(g2)
    if m is None:
        ultimi["sha256_vecchio"] = h2.hexdigest(); fine2 = True; continue
    q = json.loads(l2)
    assert q["step"] == r["step"] == n == m, (n, m, q["step"], r["step"])
    ultimi["ultimo_passo_comune"] = q["step"]
    a, b = dict(piatto(r)), dict(piatto(q))
    confrontati += 1; diverse = []
    for k in sorted(set(a) | set(b)):
        if tempo(k):
            escluse.add(k); continue
        viste.add(k)
        x, y = a.get(k, "assente"), b.get(k, "assente")
        if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
            continue
        diverse.append(k)
        c = chiavi.setdefault(k, {"passi_diversi": 0, "primo": r["step"], "max_diff_rel": 0.0, "es": [x if not isinstance(x, list) else "lista", y if not isinstance(y, list) else "lista"]})
        c["passi_diversi"] += 1
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            c["max_diff_rel"] = max(c["max_diff_rel"], abs(x - y) / max(abs(x), abs(y), 1e-30))
    if diverse:
        primo = primo or {"passo": r["step"], "chiavi": diverse[:12], "quante": len(diverse)}
    else:
        uguali += 1
if not fine2:
    for m, l2, h2 in g2:
        if m is None:
            ultimi["sha256_vecchio"] = h2.hexdigest()
print(json.dumps({**ultimi, "record_confrontati": confrontati, "record_identici": uguali, "primo_diverso": primo, "chiavi_confrontate": len(viste),
                  "chiavi_escluse_perche_tempi_o_memoria": sorted(escluse), "chiavi_mai_diverse": len(viste - set(chiavi)), "esempi_chiavi": sorted(viste)[:60],
                  "diverse": dict(sorted(chiavi.items(), key=lambda z: -z[1]["passi_diversi"])[:40])}, indent=1), file=sys.stderr)
