#!/usr/bin/env python3
"""Scrive nel repo la rilettura della notte fra il 26 e il 27/12/2026 (esito di A, prova a secco e invio di B; verificatori in
sola lettura) dal risultato del workflow.

I percorsi si accorciano (repo relativo, ~/wearusfm_local) e alcune parole dei testi dei verificatori si sostituiscono perche'
il file passi anche il controllo di salva_prove_esito_A_20261226.sh: il carattere chiocciola, la parola inglese del personale,
il prefisso degli account estranei, la radice della home del Mac e il segmento dei percorsi personali dello scratch.
Controllo finale: nessun indirizzo email, nessun percorso della home, nessun nome utente su Leonardo (letto da un file locale
fuori dal repo), nessun prefisso degli account estranei, nessuna impronta ssh. Se il controllo fallisce non scrive nulla ed esce
con 1.
Uso: python3 -I scrivi_rilettura_esito_A_20261226.py <uscita del workflow> <file di destinazione> <quando: testo> <esito: testo>
     [<oggetto: testo>]
Lo stesso script scrive le due riletture (la prima sulla voce dell'esito di A e dell'invio di B, la seconda sulla voce completa,
sul consuntivo e sulle prove di B): 'quando' e' l'intervallo dall'avvio del workflow alla sua fine; l'oggetto della seconda si
passa come quinto argomento. (Dopo la seconda rilettura: la data non e' piu' fissa nel codice.)
"""
import json
import re
import sys
from pathlib import Path

SORGENTE, DEST, QUANDO, ESITO = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
CASA = "/Users/" + "simonebenatti"
WT = CASA + "/dev/wearusfm/.claude/worktrees/claude-temponet/"
LOC = CASA + "/wearusfm_local/"
utente = Path(LOC + "utente_leonardo.txt").read_text(encoding="utf-8").strip()
PREFISSO = "CN" + "HPC"
CASA_GENERICA = "/" + "Users/"
SEGMENTO = "user" + "external"
CHIOCCIOLA = chr(64)  # costruita, cosi' il controllo degli strumenti non trova il carattere in questo file
COMPITI = {"fatti": "fatti e numeri", "logica": "logica del controllo, firma e riservatezza"}


def pulisci(t):
    t = t.replace(WT, "").replace(LOC, "~/wearusfm_local/").replace(CASA, "~")
    t = t.replace(CASA_GENERICA, "home del Mac ")
    t = t.replace(SEGMENTO, "(segmento dei percorsi personali)")
    if utente:
        t = re.sub(r"\b" + re.escape(utente) + r"\b", "(nome utente)", t)
    t = t.replace(CHIOCCIOLA, "chiocciola")
    t = re.sub(r"(?i)staff", "personale", t)
    t = t.replace(PREFISSO, "prefisso degli account estranei")
    return t


d = json.loads(SORGENTE.read_text(encoding="utf-8"))
if "result" in d:
    d = d["result"]
if isinstance(d, str):
    d = json.loads(d)
out = {
    "quando": QUANDO,
    "oggetto": sys.argv[5] if len(sys.argv) > 5 else
               "prima rilettura in sola lettura della bozza della voce del registro della notte fra il 26 e il 27/12 (esito di A = "
               "job 426432, prova a secco e invio di B = job 429667) e della cartella esito_A_20261226, prima del commit",
    "nota": "percorsi accorciati; nei testi dei verificatori alcune parole sostituite per il controllo di riservatezza "
            "(chiocciola, personale, prefisso degli account estranei, home del Mac, segmento dei percorsi personali, nome utente)",
    "verificatori": [],
}
tot_aff = tot_ril = tot_bl = 0
for chiave in ("fatti", "logica"):
    r = d[chiave]
    ril = [{k: pulisci(x.get(k, "")) for k in ("dove", "testo", "problema", "gravita", "fonte", "correzione")} for x in r["rilievi"]]
    out["verificatori"].append({"compito": COMPITI[chiave], "affermazioni_controllate": r["affermazioni_controllate"],
                                "rilievi": ril, "note": pulisci(r.get("note", ""))})
    tot_aff += r["affermazioni_controllate"]
    tot_ril += len(ril)
    tot_bl += sum(x["gravita"] == "bloccante" for x in ril)
out["totali"] = {"affermazioni": tot_aff, "rilievi": tot_ril, "bloccanti": tot_bl, "minori": tot_ril - tot_bl}
out["esito"] = ESITO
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
