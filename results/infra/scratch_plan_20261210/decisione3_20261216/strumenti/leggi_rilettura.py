#!/usr/bin/env python3
"""Stampa gli esiti dei lettori di una rilettura (journal di un workflow): rilievi con gravita', fonte e correzione.

Uso: leggi_rilettura.py <journal.jsonl> [massimo caratteri per campo]
"""
import json
import sys


def main():
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 700
    n = 0
    for riga in open(sys.argv[1], encoding="utf-8"):
        try:
            r = json.loads(riga)
        except Exception:
            continue
        if r.get("type") != "result":
            continue
        v = r.get("result") or r.get("value") or r.get("output")
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                print("esito non json:", v[:300])
                continue
        if not isinstance(v, dict) or "rilievi" not in v:
            print("chiavi:", list(r.keys()))
            continue
        n += 1
        bl = [x for x in v["rilievi"] if x.get("gravita") == "bloccante"]
        mi = [x for x in v["rilievi"] if x.get("gravita") != "bloccante"]
        print(f"===== lettore {n}: controllate {v.get('affermazioni_controllate')}; bloccanti {len(bl)}; minori {len(mi)}")
        for x in bl + mi:
            print(f"- [{x['gravita']}] {x['dove'][:160]}")
            print(f"    affermazione: {x['affermazione'][:lim]}")
            print(f"    fonte: {x['fonte'][:lim]}")
            print(f"    problema: {x['problema'][:lim]}")
            print(f"    correzione: {x['correzione'][:lim]}")
        print("  confermati:")
        for c in v.get("confermati_importanti", []):
            print(f"    + {c[:260]}")
        print("  non verificabili:")
        for c in v.get("non_verificabili", []):
            print(f"    ? {c[:300]}")
    print("lettori finiti:", n)


if __name__ == "__main__":
    main()
