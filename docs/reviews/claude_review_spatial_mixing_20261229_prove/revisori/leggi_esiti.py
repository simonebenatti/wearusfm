"""Rende leggibile l'uscita del workflow di review (JSON) in un file di testo, senza cambiarne il contenuto."""
import json, sys, textwrap
src, dst = sys.argv[1], sys.argv[2]
labels, results = {}, {}
for line in open(src, encoding="utf-8"):
    d = json.loads(line)
    if d.get("type") == "started":
        labels[d["key"]] = d["label"]
    elif d.get("type") == "result":
        r = d["result"]
        results[labels[d["key"]]] = json.loads(r) if isinstance(r, str) else r
GRUPPI = [("segnale", ["ordine", "maschere"]), ("struttura", ["geometria", "test"]), ("esperimento", ["parita", "scienza"])]
data = [{"gruppo": k, "aree": dims, "review": [results.get("review:" + d) for d in dims], "verifica": results.get("verifica:" + k)} for k, dims in GRUPPI]
out = []
def w(s=""):
    out.append(s)
for g in data:
    w("=" * 110)
    w(f"GRUPPO {g['gruppo']}  (aree: {', '.join(g['aree'])})")
    for area, r in zip(g["aree"], g["review"]):
        w("-" * 110)
        w(f"REVIEW · area {area}")
        if r is None:
            w("  (nessuna consegna)"); continue
        w("SINTESI"); w(r["sintesi"]); w()
        for x in r["rilievi"]:
            w(f"[{x['id']}] ({x['gravita']}, confidenza {x['confidenza']}) {x['titolo']}")
            w("  AFFERMAZIONE: " + x["affermazione"])
            w("  PROVA: " + x["prova"])
            if x.get("correzione"):
                w("  CORREZIONE: " + x["correzione"])
            w()
        w("VERIFICHE ESEGUITE")
        for v in r["verifiche"]:
            w(f"  - {v['cosa']} | script: {v.get('script','')} | uscita: {v.get('uscita','')} | esito: {v['esito']}")
        w("NON VERIFICATO")
        for n in r["non_verificato"]:
            w("  - " + n)
        w("RAPPORTO: " + r["rapporto"]); w()
    w("-" * 110)
    w(f"VERIFICA AVVERSARIA · gruppo {g['gruppo']}")
    v = g.get("verifica")
    if v is None:
        w("  (nessuna consegna) " + str(g.get("errore")))
        continue
    for x in v["verdetti"]:
        w(f"[{x['id']}] area {x['area']} → {x['verdetto'].upper()}" + (f" (gravità proposta: {x['gravita_proposta']})" if x.get("gravita_proposta") else ""))
        w("  MOTIVO: " + x["motivo"])
        w("  PROVA: " + x["prova"])
        if x.get("affermazione_corretta"):
            w("  RISCRITTURA: " + x["affermazione_corretta"])
        w()
    w("NUOVI RILIEVI DEL VERIFICATORE")
    for x in v["nuovi_rilievi"]:
        w(f"[{x['id']}] ({x['gravita']}, confidenza {x['confidenza']}) {x['titolo']}")
        w("  AFFERMAZIONE: " + x["affermazione"])
        w("  PROVA: " + x["prova"])
        if x.get("correzione"):
            w("  CORREZIONE: " + x["correzione"])
        w()
    w("RAPPORTO: " + v["rapporto"]); w()
open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
n_r = sum(len(r["rilievi"]) for g in data for r in g["review"] if r)
n_v = sum(len(g["verifica"]["verdetti"]) for g in data if g.get("verifica"))
n_n = sum(len(g["verifica"]["nuovi_rilievi"]) for g in data if g.get("verifica"))
print("rilievi", n_r, "verdetti", n_v, "nuovi", n_n, "righe", len(out))
from collections import Counter
print("gravita", Counter(x["gravita"] for g in data for r in g["review"] if r for x in r["rilievi"]))
print("verdetti", Counter(x["verdetto"] for g in data if g.get("verifica") for x in g["verifica"]["verdetti"]))
print("per area", {a: len(r["rilievi"]) for g in data for a, r in zip(g["aree"], g["review"]) if r})
