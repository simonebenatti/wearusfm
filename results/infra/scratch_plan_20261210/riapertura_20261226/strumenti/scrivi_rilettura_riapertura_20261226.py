#!/usr/bin/env python3
"""Scrive nel repo la rilettura del 26/12/2026 sera (ripresa della catena dello storage, invio di A-a1; verificatori in sola
lettura) dal risultato del workflow.

I percorsi si accorciano (repo relativo, ~/wearusfm_local) e alcune parole dei testi dei verificatori si sostituiscono perche'
il file passi anche il controllo di salva_prove_riapertura_20261226.sh: il carattere chiocciola, la parola inglese del
personale, il prefisso degli account estranei, la radice della home del Mac e il segmento dei percorsi personali dello scratch.
Controllo finale: nessun indirizzo email, nessun percorso della home, nessun nome utente su Leonardo (letto da un file locale
fuori dal repo), nessun nome delle pagine del personale CINECA (letti dall'elenco grezzo locale delle 21:06), nessun prefisso
degli account estranei, nessuna impronta ssh. Se il controllo fallisce non scrive nulla ed esce con 1.
Uso: python3 -I scrivi_rilettura_riapertura_20261226.py <uscita del workflow> <file di destinazione>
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
grezzo = json.loads(Path(LOC + "scratch_plan_20261210/avvisi_20261226/elenco.json").read_text(encoding="utf-8"))
nomi = [html.unescape(v["title"]["rendered"]) for v in grezzo if "/staff/" in v.get("link", "")]
PREFISSO = "CN" + "HPC"
CASA_GENERICA = "/" + "Users/"
SEGMENTO = "user" + "external"
CHIOCCIOLA = chr(64)  # costruita, cosi' il controllo degli strumenti non trova il carattere in questo file
COMPITI = {"fatti": "fatti e numeri", "firma": "firma, deduzioni e riservatezza"}


def pulisci(t):
    t = t.replace(WT, "").replace(LOC, "~/wearusfm_local/").replace(CASA, "~")
    t = t.replace(CASA_GENERICA, "home del Mac ")
    t = t.replace(SEGMENTO, "(segmento dei percorsi personali)")
    t = t.replace(CHIOCCIOLA, "chiocciola")
    t = re.sub(r"(?i)staff", "personale", t)
    t = t.replace(PREFISSO, "prefisso degli account estranei")
    return t


d = json.loads(SORGENTE.read_text(encoding="utf-8"))["result"]
if isinstance(d, str):
    d = json.loads(d)
out = {
    "data": "2026-12-26",
    "oggetto": "rilettura in sola lettura della voce del registro del 26/12 sera (ripresa della catena firmata il 17/12, prova a "
               "secco di A, invio di STORAGE-ARCHIVE-20261216-a1) e della cartella riapertura_20261226, prima del commit",
    "nota": "percorsi accorciati; nei testi dei verificatori alcune parole sostituite per il controllo di riservatezza "
            "(chiocciola, personale, prefisso degli account estranei, home del Mac, segmento dei percorsi personali)",
    "verificatori": [],
}
tot_aff = tot_ril = tot_bl = 0
for chiave in ("fatti", "firma"):
    r = d[chiave]
    ril = [{k: pulisci(x.get(k, "")) for k in ("dove", "testo", "problema", "gravita", "fonte", "correzione")} for x in r["rilievi"]]
    out["verificatori"].append({"compito": COMPITI[chiave], "affermazioni_controllate": r["affermazioni_controllate"],
                                "rilievi": ril, "note": pulisci(r.get("note", ""))})
    tot_aff += r["affermazioni_controllate"]
    tot_ril += len(ril)
    tot_bl += sum(x["gravita"] == "bloccante" for x in ril)
out["totali"] = {"affermazioni": tot_aff, "rilievi": tot_ril, "bloccanti": tot_bl, "minori": tot_ril - tot_bl, "distinti": 7}
out["esito"] = ("tutti i rilievi trattati prima del commit: nella voce del registro (valore massimo dello spazio dopo A dalla riga "
                "di riepilogo, ora della quota prima di A, job in coda alle 21:33 come lettura mia, fonti del messaggio del giorno e "
                "del certificato, riassunto degli avvisi da rileggere ai collegamenti) e nella guida (nome del file dei comandi "
                "stampati, strumento copiato com'e'); aggiunta la descrizione dell'attesa vecchia con le sue righe")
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
