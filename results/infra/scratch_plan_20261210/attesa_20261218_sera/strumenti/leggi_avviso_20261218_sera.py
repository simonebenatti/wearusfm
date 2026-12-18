#!/usr/bin/env python3
# Legge, solo sul Mac, l'elenco degli avvisi CINECA e l'avviso nuovo del 18/12 sera scaricati dal sito pubblico (API WordPress).
# Le pagine del personale (nomi di persone) non si stampano. Uso: python3 -I leggi_avviso_20261218_sera.py ELENCO.json AVVISO.json
import html
import json
import re
import sys

elenco = json.load(open(sys.argv[1], encoding="utf-8"))
print("ELENCO (piu' recenti per primi):")
for v in elenco:
    if "/staff/" in v.get("link", ""):
        print("  - pagina del personale omessa")
        continue
    print(f"  - {v['date_gmt']} | mod {v['modified_gmt']} | {html.unescape(v['title']['rendered'])} | {v['link']}")

voci = json.load(open(sys.argv[2], encoding="utf-8"))
print()
print("AVVISO NUOVO: voci trovate", len(voci))
for v in voci:
    print("titolo:", html.unescape(v["title"]["rendered"]))
    print("pubblicato (UTC):", v["date_gmt"], "| modificato (UTC):", v["modified_gmt"])
    print("collegamento:", v["link"])
    grezzo = v["content"]["rendered"]
    grezzo = re.sub(r"</(p|li|h[1-6]|div|ul|ol|tr)>", "\n", grezzo)
    grezzo = re.sub(r"<br\s*/?>", "\n", grezzo)
    testo = html.unescape(re.sub(r"<[^>]+>", " ", grezzo))
    righe = [re.sub(r"[ \t]+", " ", r).strip() for r in testo.splitlines()]
    righe = [r for r in righe if r]
    print("parole:", sum(len(r.split()) for r in righe))
    print("---- testo ----")
    for r in righe:
        print(r)
    print("---- fine ----")
