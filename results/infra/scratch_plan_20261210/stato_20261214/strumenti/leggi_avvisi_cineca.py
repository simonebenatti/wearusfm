#!/usr/bin/env python3
"""Rilegge gli ultimi avvisi pubblici di CINECA (sito pubblico, nessun dato personale nella richiesta) e scrive in un file
solo quelli che nominano Leonardo. Sola lettura, nessun accesso a Leonardo.

Uso:  python3 leggi_avvisi_cineca.py <file di uscita> [quanti articoli, default 12]
Codici: 0 letto; 1 pagina non leggibile.
"""
import datetime
import html
import json
import subprocess
import sys

dest = sys.argv[1]
quanti = int(sys.argv[2]) if len(sys.argv) > 2 else 12
url = f"https://www.hpc.cineca.it/wp-json/wp/v2/posts?per_page={quanti}&orderby=date&order=desc&_fields=date_gmt,link,title"
r = subprocess.run(["curl", "-sL", "--max-time", "40", "-A", "Mozilla/5.0 (docs check)", url], capture_output=True, text=True)
righe = [f"# Letto alle {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (ora locale) da {url}",
         "# Restano solo gli avvisi (indirizzi con /newsletter/) che nominano Leonardo; ora di pubblicazione in UTC."]
codice = 0
try:
    articoli = json.loads(r.stdout)
    avvisi = [v for v in articoli if "/newsletter/" in v.get("link", "")]
    tenuti = [v for v in avvisi if "leonardo" in (v.get("title", {}).get("rendered", "") + v.get("link", "")).lower()]
    for v in tenuti:
        righe.append(f"{v.get('date_gmt')} UTC | {html.unescape(v.get('title', {}).get('rendered', '?'))} | {v.get('link')}")
    piu_recente = max((v.get("date_gmt", "") for v in avvisi), default="")
    righe.append(f"# Articoli letti: {len(articoli)}; avvisi fra questi: {len(avvisi)}; su Leonardo: {len(tenuti)}; omessi (altri "
                 f"sistemi o corsi): {len(avvisi) - len(tenuti)}. Avviso piu' recente di qualunque tipo: {piu_recente} UTC.")
except ValueError:
    righe.append(f"notizie non leggibili (curl ha risposto con codice {r.returncode}, {len(r.stdout)} caratteri)")
    codice = 1
with open(dest, "w", encoding="utf-8") as f:
    f.write("\n".join(righe) + "\n")
print("\n".join(righe))
sys.exit(codice)
