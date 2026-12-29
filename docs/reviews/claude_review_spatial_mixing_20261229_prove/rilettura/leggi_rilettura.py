"""Rende leggibili gli esiti di una rilettura della review (registro del workflow -> testo).
Primo giro: rilievi con riga e testo della bozza. Secondo giro: anche l'esito del trattamento dei rilievi del primo."""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
labels, out, tot, nril, nbl, ntr, nris = {}, [], 0, 0, 0, 0, 0
for line in open(src, encoding="utf-8"):
    d = json.loads(line)
    if d.get("type") == "started":
        labels[d.get("key")] = d.get("label")
    if d.get("type") == "result":
        r = d.get("result") or {}
        if not isinstance(r, dict):
            continue
        lab = labels.get(d.get("key"), d.get("key"))
        ril = r.get("rilievi") or []
        tr = r.get("trattamento") or []
        tot += r.get("affermazioni_controllate") or 0
        nril += len(ril)
        nbl += sum(1 for x in ril if x.get("gravita") == "bloccante")
        ntr += len(tr)
        nris += sum(1 for x in tr if x.get("esito") == "risolto")
        out.append("=" * 100)
        out.append(f"{lab}: affermazioni controllate {r.get('affermazioni_controllate')}, rilievi {len(ril)}"
                   + (f", rilievi del giro precedente esaminati {len(tr)}" if tr else ""))
        for x in tr:
            out.append(f"\n  TRATTAMENTO [{x.get('esito')}] {x.get('rilievo')}" + (f"\n    NOTA: {x.get('nota')}" if x.get("nota") else ""))
        for i, x in enumerate(sorted(ril, key=lambda x: x.get("riga", 0)), 1):
            dove = f"riga {x.get('riga')}" if "riga" in x else x.get("dove")
            out.append(f"\n[{i}] {dove} ({x.get('gravita')})")
            out.append(f"  TESTO: {x.get('testo_bozza', x.get('testo'))}")
            out.append(f"  PROBLEMA: {x.get('problema')}")
            out.append(f"  FONTE: {x.get('fonte')}")
            out.append(f"  CORREZIONE: {x.get('correzione')}")
        if r.get("non_controllabili"):
            out.append(f"\nNON CONTROLLABILI: {r.get('non_controllabili')}")
testa = f"TOTALE: affermazioni controllate {tot}, rilievi {nril}, di cui bloccanti {nbl}"
if ntr:
    testa += f"; rilievi del giro precedente esaminati {ntr}, di cui risolti {nris}"
out.insert(0, testa + "\n")
open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
print(testa)
