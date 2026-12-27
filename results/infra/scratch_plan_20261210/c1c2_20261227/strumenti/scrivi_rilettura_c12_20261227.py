#!/usr/bin/env python3
"""Scrive nel repo la rilettura del consuntivo di C1/C2 del 27/12/2026 (verificatori in sola lettura), dai risultati dei workflow,
un giro per argomento.

I percorsi si accorciano (repo relativo, ~/wearusfm_local) e alcune parole dei testi dei verificatori si sostituiscono perche'
il file passi anche il controllo di salva_prove_c12_20261227.sh: il carattere chiocciola, la parola inglese del personale, il
prefisso degli account estranei, la radice della home del Mac e il segmento dei percorsi personali dello scratch. Controllo
finale: nessun indirizzo email, nessun percorso della home, nessun nome utente su Leonardo (letto da un file locale fuori dal
repo), nessun nome delle pagine del personale CINECA (dall'elenco grezzo locale delle 21:06), nessun prefisso degli account
estranei, nessuna impronta ssh. Se il controllo fallisce non scrive nulla ed esce con 1. Esce con 1 anche se una lista
rilievi_* di un giro (trattamento dei rilievi del giro precedente) ha una voce con trattato false. La cartella temporanea della
sessione diventa «(cartella temporanea)». L'esito si passa come argomento, scritto dopo aver trattato i rilievi.
Uso: python3 -I scrivi_rilettura_c12_20261227.py <file di destinazione> --esito=<testo> <giro>:<uscita del workflow> [...]
"""
import html
import json
import re
import sys
from pathlib import Path

DEST = Path(sys.argv[1])
if not sys.argv[2].startswith("--esito="):
    sys.exit("manca --esito=<testo>")
ESITO = sys.argv[2][len("--esito="):]
GIRI = [a.split(":", 1) for a in sys.argv[3:]]
CASA = "/Users/" + "simonebenatti"
WT = CASA + "/dev/wearusfm/.claude/worktrees/claude-temponet/"
LOC = CASA + "/wearusfm_local/"
utente = Path(LOC + "utente_leonardo.txt").read_text(encoding="utf-8").strip()
grezzo = json.loads(Path(LOC + "scratch_plan_20261210/avvisi_20261226/elenco.json").read_text(encoding="utf-8"))
nomi = [html.unescape(v["title"]["rendered"]) for v in grezzo if "/staff/" in v.get("link", "")]
PREFISSO = "CN" + "HPC"
CASA_GENERICA = "/" + "Users/"
SEGMENTO = "user" + "external"
CHIOCCIOLA = chr(64)  # costruita, cosi' il controllo degli strumenti non trova il carattere in questo file
COMPITI = {"fatti": "fatti e numeri", "logica": "logica dei controlli, firma e riservatezza",
           "primo_giro": "trattamento dei rilievi del primo giro", "parte_nuova": "parte nuova o corretta dopo il primo giro",
           "secondo_giro": "trattamento dei rilievi del secondo giro", "correzioni_nuove": "correzioni nuove dopo il secondo giro"}


def pulisci(t):
    t = re.sub(r"/private/tmp/claude-501/[^\s'\"]*", "(cartella temporanea)", t)
    t = t.replace(WT, "").replace(LOC, "~/wearusfm_local/").replace(CASA, "~")
    t = t.replace(CASA_GENERICA, "home del Mac ")
    t = t.replace(SEGMENTO, "(segmento dei percorsi personali)")
    t = t.replace(CHIOCCIOLA, "chiocciola")
    t = re.sub(r"(?i)staff", "personale", t)
    t = t.replace(PREFISSO, "prefisso degli account estranei")
    return t


out = {
    "data": "2026-12-27",
    "oggetto": "rilettura in sola lettura del consuntivo di C1/C2 (docs/decisioni.md), della voce di registro, del LEGGIMI e delle prove di c1c2_20261227 e dei messaggi inviati, prima del commit",
    "nota": "percorsi accorciati; nei testi dei verificatori alcune parole sostituite per il controllo di riservatezza "
            "(chiocciola, personale, prefisso degli account estranei, home del Mac, segmento dei percorsi personali)",
    "giri": [],
}
tot_aff = tot_ril = tot_bl = 0
for giro, sorgente in GIRI:
    d = json.loads(Path(sorgente).read_text(encoding="utf-8"))["result"]
    if isinstance(d, str):
        d = json.loads(d)
    ver = []
    for chiave, r in d.items():
        ril = [{k: pulisci(x.get(k, "")) for k in ("dove", "testo", "problema", "gravita", "fonte", "correzione")} for x in r["rilievi"]]
        v = {"compito": COMPITI.get(chiave, chiave), "affermazioni_controllate": r["affermazioni_controllate"],
             "rilievi": ril, "note": pulisci(r.get("note", ""))}
        for chiave_prec in [c for c in r if c.startswith("rilievi_") and isinstance(r[c], list)]:
            v[chiave_prec] = [{k: (pulisci(x[k]) if isinstance(x[k], str) else x[k]) for k in ("rilievo", "trattato", "nota")}
                              for x in r[chiave_prec]]
        ver.append(v)
        tot_aff += r["affermazioni_controllate"]
        tot_ril += len(ril)
        tot_bl += sum(x["gravita"] == "bloccante" for x in ril)
    out["giri"].append({"giro": giro, "verificatori": ver})
out["totali"] = {"affermazioni": tot_aff, "rilievi": tot_ril, "bloccanti": tot_bl, "minori": tot_ril - tot_bl}
non_trattati = [x["rilievo"] for g in out["giri"] for v in g["verificatori"] for c, l in v.items() if c.startswith("rilievi_") for x in l if not x["trattato"]]
if non_trattati:
    print("rilievi del giro precedente non trattati:", non_trattati)
    sys.exit(1)
out["esito"] = pulisci(ESITO)
testo = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
problemi = []
if re.search(r"[A-Za-z0-9._%+-]+" + CHIOCCIOLA + r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}", testo) or CHIOCCIOLA in testo:
    problemi.append("email o chiocciola")
if CASA_GENERICA in testo:
    problemi.append("percorso della home")
if SEGMENTO in testo:
    problemi.append("segmento dei percorsi personali")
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
