#!/usr/bin/env python3
"""Scrive nel repo l'esito della rilettura della voce della firma (17/12/2026), dal journal del workflow, senza percorsi assoluti
del Mac. Uso: scrivi_rilettura_firma_20261217.py <journal.jsonl> <file di destinazione>"""
import json
import sys

SOSTITUZIONI = [
    ("/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210/firma_20261217/", "F/"),
    ("/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/", "R/"),
    ("/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/", "L/"),
    ("/Users/simonebenatti/wearusfm_local/logs/", "~/wearusfm_local/logs/"),
]
NOMI = ["proposta", "coerenza", "stato"]  # ordine dei risultati nel journal, riconosciuto dal contenuto qui sotto


def pulisci(x):
    if isinstance(x, str):
        for a, b in SOSTITUZIONI:
            x = x.replace(a, b)
        return x
    if isinstance(x, list):
        return [pulisci(v) for v in x]
    if isinstance(x, dict):
        return {k: pulisci(v) for k, v in x.items()}
    return x


def compito(r):
    t = json.dumps(r, ensure_ascii=False)
    if "20:16:33" in t or "risvegli" in t:
        return "stato"
    if "MAX_COPY_KB 73400320" in t or "ALL_SPECS" in t:
        return "proposta"
    return "coerenza"


risultati = []
for riga in open(sys.argv[1], encoding="utf-8"):
    try:
        d = json.loads(riga)
    except ValueError:
        continue
    if d.get("type") != "result":
        continue
    r = d.get("result") or d.get("value") or d
    if isinstance(r, dict) and isinstance(r.get("result"), dict):
        r = r["result"]
    risultati.append(r)
conteggi, rilievi = [], []
for r in risultati:
    c = compito(r)
    ril = r.get("rilievi", [])
    conteggi.append({"compito": c, "controllate": r.get("affermazioni_controllate"), "rilievi": len(ril),
                     "bloccanti": sum(x.get("gravita") == "bloccante" for x in ril)})
    rilievi += [{"compito": c, **x} for x in ril]
uscita = {
    "nota": ("Rilettura in sola lettura del 17/12/2026, dopo la firma di Simone e prima del commit: tre verificatori fact-checker "
             "(solo Read) sulla voce di docs/decisioni.md, sulle due voci del registro e sulle guide. Compiti: 'proposta' (voce "
             "contro PROPOSTA.md, script, stampa_comandi.sh), 'stato' (login sospeso, letture, attese, contro le prove), "
             "'coerenza' (registro e guide contro la voce). Tutti i rilievi sono stati corretti prima del commit. R/ = radice del "
             "worktree, F/ = cartella firma_20261217, L/ = ~/wearusfm_local/scratch_plan_20261210."),
    "verificatori": len(risultati),
    "affermazioni_controllate": sum(x["controllate"] or 0 for x in conteggi),
    "conteggi": conteggi,
    "rilievi": rilievi,
    "note": [{"compito": compito(r), "note": r.get("note", "")} for r in risultati],
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(pulisci(uscita), f, ensure_ascii=False, indent=1)
    f.write("\n")
print(len(risultati), "verificatori;", uscita["affermazioni_controllate"], "affermazioni;",
      sum(x["bloccanti"] for x in conteggi), "bloccanti;", len(rilievi), "rilievi in tutto;", [(x["compito"], x["controllate"], x["rilievi"]) for x in conteggi])
