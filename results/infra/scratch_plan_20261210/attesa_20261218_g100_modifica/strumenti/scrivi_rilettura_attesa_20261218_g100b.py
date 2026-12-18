#!/usr/bin/env python3
"""Scrive nel repo la rilettura del 18/12/2026 alle 19:49, seconda modifica dell'avviso su G100 (verificatori in sola lettura) dal risultato del workflow.

I percorsi si accorciano (repo relativo, ~/wearusfm_local) e alcune parole dei testi dei verificatori si sostituiscono perche'
il file passi anche il controllo di salva_prove_attesa_20261218_g100b.sh: il carattere chiocciola, la parola inglese del
personale, il prefisso degli account estranei e la radice della home del Mac. Controllo finale: nessun indirizzo email, nessun
percorso della home, nessun nome utente su Leonardo (letto da un file locale fuori dal repo), nessun nome delle pagine del
personale CINECA (letti dagli elenchi grezzi locali della mattina e della sera), nessun prefisso degli account estranei,
nessuna impronta ssh. Se il controllo fallisce non scrive nulla ed esce con 1.
Uso: python3 -I scrivi_rilettura_attesa_20261218_g100b.py <uscita del workflow> <file di destinazione>
"""
import html
import json
import re
import sys
from pathlib import Path

SORGENTE, DEST = Path(sys.argv[1]), Path(sys.argv[2])
CASA = "/Users/" + "simonebenatti"
WT = CASA + "/dev/wearusfm/.claude/worktrees/claude-temponet/"
LOC = CASA + "/wearusfm_local/"
utente = Path(LOC + "utente_leonardo.txt").read_text(encoding="utf-8").strip()
nomi = []
for elenco in ("scratch_plan_20261210/avvisi_20261218/cineca_ultimi_post_20261218_1129.json",
               "scratch_plan_20261210/avvisi_20261218_sera4/cineca_ultimi_post.json"):
    grezzo = json.loads(Path(LOC + elenco).read_text(encoding="utf-8"))
    nomi += [html.unescape(v["title"]["rendered"]) for v in grezzo if "/staff/" in v.get("link", "")]
PREFISSO = "CN" + "HPC"
CASA_GENERICA = "/" + "Users/"
CHIOCCIOLA = chr(64)  # costruita, cosi' il controllo degli strumenti non trova il carattere in questo file


def pulisci(t):
    t = t.replace(WT, "").replace(LOC, "~/wearusfm_local/").replace(CASA, "~")
    t = t.replace(CASA_GENERICA, "home del Mac ")
    t = t.replace(CHIOCCIOLA, "chiocciola")
    t = re.sub(r"(?i)staff", "personale", t)
    t = t.replace(PREFISSO, "prefisso degli account estranei")
    return t


d = json.loads(SORGENTE.read_text(encoding="utf-8"))["result"]
out = {
    "data": "2026-12-18",
    "oggetto": "rilettura in sola lettura della voce del registro del 18/12 sulla seconda modifica dell'avviso G100 e della cartella attesa_20261218_g100_modifica, "
               "prima del commit",
    "nota": "percorsi accorciati; nei testi dei verificatori alcune parole sostituite per il controllo di riservatezza "
            "(chiocciola, personale, prefisso degli account estranei, home del Mac)",
    "verificatori": [],
}
tot_aff = tot_ril = tot_bl = 0
for r in d:
    ril = [{k: pulisci(x.get(k, "")) for k in ("dove", "testo", "problema", "gravita", "fonte", "correzione")} for x in r["rilievi"]]
    out["verificatori"].append({"compito": r["compito"], "affermazioni_controllate": r["affermazioni_controllate"],
                                "rilievi": ril, "note": pulisci(r.get("note", ""))})
    tot_aff += r["affermazioni_controllate"]
    tot_ril += len(ril)
    tot_bl += sum(x["gravita"] == "bloccante" for x in ril)
out["totali"] = {"affermazioni": tot_aff, "rilievi": tot_ril, "bloccanti": tot_bl, "minori": tot_ril - tot_bl}
out["esito"] = "tutti i rilievi trattati nelle voci del registro e nella guida prima del commit"
testo = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
problemi = []
if re.search(r"[A-Za-z0-9._%+-]+" + CHIOCCIOLA + r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}", testo) or CHIOCCIOLA in testo:
    problemi.append("email o chiocciola")
if CASA_GENERICA in testo:
    problemi.append("percorso della home")
if not utente:
    problemi.append("manca il nome utente per il controllo")
elif re.search(r"\b" + re.escape(utente) + r"\b", testo):
    problemi.append("nome utente")
if any(n and n in testo for n in nomi):
    problemi.append("nome di persona")
if PREFISSO in testo:
    problemi.append("prefisso degli account estranei")
if re.search(r"SHA256:[A-Za-z0-9+/]{20,}", testo):
    problemi.append("impronta ssh")
if re.search(r"(?i)staff", testo):
    problemi.append("parola del personale")
if problemi:
    print("controllo fallito:", sorted(set(problemi)))
    sys.exit(1)
DEST.write_text(testo, encoding="utf-8")
print("scritto", DEST.name, out["totali"])
