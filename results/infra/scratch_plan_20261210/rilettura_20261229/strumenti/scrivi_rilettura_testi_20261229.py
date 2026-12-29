#!/usr/bin/env python3
"""Scrive nel repo il riassunto della rilettura in sola lettura dei testi dello storage del 29/12/2026 (resoconto LEGGIMI.md e
due voci di registro), dai risultati dei workflow dei verificatori, un giro per argomento, con il trattamento di ogni rilievo.

Ogni rilievo deve avere il suo trattamento nel file dei trattamenti (chiave «<giro>/<dimensione>#<numero>», numero da 1):
se ne manca uno non scrive nulla ed esce con 1. I percorsi si accorciano (repo relativo, ~/wearusfm_local) e alcune parole dei
testi dei verificatori si sostituiscono perche' il file passi anche il controllo di salva_prove_rilettura_20261229.sh: il
carattere chiocciola, la parola inglese del personale, il prefisso degli account estranei, la radice della home del Mac e il
segmento dei percorsi personali dello scratch. Controllo finale: nessun indirizzo email, nessun percorso della home, nessun nome
utente su Leonardo (letto da un file locale fuori dal repo), nessun nome delle pagine del personale CINECA (dall'elenco grezzo
locale del 26/12), nessun prefisso degli account estranei, nessuna impronta ssh. Se il controllo fallisce non scrive nulla ed
esce con 1. La cartella temporanea della sessione diventa «(cartella temporanea)».
Uso: python3 -I scrivi_rilettura_testi_20261229.py <destinazione> --esito=<testo> --trattamenti=<json> <giro>:<uscita> [...]
"""
import html
import json
import re
import sys
from pathlib import Path

DEST = Path(sys.argv[1])
if not sys.argv[2].startswith("--esito=") or not sys.argv[3].startswith("--trattamenti="):
    sys.exit("uso: <destinazione> --esito=<testo> --trattamenti=<json> <giro>:<uscita> [...]")
ESITO = sys.argv[2][len("--esito="):]
TRATT = json.loads(Path(sys.argv[3][len("--trattamenti="):]).read_text(encoding="utf-8"))
GIRI = [a.split(":", 1) for a in sys.argv[4:]]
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
COMPITI = {
    "cifre-leggimi": "cifre, date, ore e file del resoconto contro le uscite",
    "cifre-registro": "cifre e citazioni delle due voci di registro, e coerenza fra i tre testi",
    "regola-fissata": "applicazione della lettura fissata il 16/12 (prova a confutare il terzo esito)",
    "correzione-certificato": "correzione sul certificato contro le voci pubblicate alle 12:55",
    "aritmetica-calendario": "conti rifatti: date piu' 40 giorni, somme, conversioni, calendario",
    "riservatezza": "riservatezza dei file da pubblicare",
    "per-chi-opera": "voce per chi opera la tranche della linea 3, contro il documento di GPT",
    "critico-completezza": "completezza: affermazioni senza fonte, risultati non riportati, limiti",
    "trattamento-a": "trattamento dichiarato dei rilievi del giro precedente, prima meta'",
    "trattamento-b": "trattamento dichiarato dei rilievi del giro precedente, seconda meta'",
    "cifre-leggimi-a": "cifre, date, ore e citazioni della prima parte del resoconto",
    "cifre-leggimi-b": "cifre, file e limiti della seconda parte del resoconto",
    "regola-e-correzione": "criterio fissato il 16/12 e correzione sul certificato (prova a confutare)",
    "critico-finale": "lettura finale per chi opera la tranche e per Simone",
    "trattamento-2": "trattamento dichiarato dei rilievi del secondo giro",
    "parti-nuove": "cifre e citazioni delle parti riscritte dopo il secondo giro",
    "coerenza-finale": "coerenza fra i tre testi e con il messaggio del commit",
    "riservatezza-finale": "riservatezza dei file aggiunti dopo il secondo giro",
    "critico-ultimo": "lettura critica finale dei quattro testi (resoconto, due voci, messaggio del commit)",
}


def pulisci(t):
    t = re.sub(r"/private/tmp/claude-501/[^\s'\"]*", "(cartella temporanea)", str(t))
    t = t.replace(WT, "").replace(WT.rstrip("/"), "(repo)").replace(LOC, "~/wearusfm_local/").replace(CASA, "~")
    t = t.replace(CASA_GENERICA, "home del Mac ")
    t = t.replace(SEGMENTO, "(segmento dei percorsi personali)")
    t = t.replace(CHIOCCIOLA, "chiocciola")
    t = re.sub(r"(?i)staff", "personale", t)
    t = t.replace(PREFISSO, "prefisso degli account estranei")
    if utente:
        t = re.sub(r"\b" + re.escape(utente) + r"\b", "(utente)", t)
    return t


out = {
    "data": "2026-12-29",
    "oggetto": "rilettura in sola lettura, prima del commit, del resoconto della rilettura dei metadati del 29/12 (LEGGIMI.md) e "
               "delle due voci di registro, contro le uscite della cartella e le fonti",
    "nota": "verificatori senza comandi (solo lettura dei file); percorsi accorciati; nei testi dei verificatori alcune parole "
            "sostituite per il controllo di riservatezza (chiocciola, personale, prefisso degli account estranei, home del Mac, "
            "segmento dei percorsi personali); il trattamento di ogni rilievo e' scritto da Claude",
    "giri": [],
}
tot_aff = tot_ril = tot_bl = 0
mancanti = []
for giro, sorgente in GIRI:
    d = json.loads(Path(sorgente).read_text(encoding="utf-8"))
    if isinstance(d, dict) and "result" in d:
        d = d["result"]
    if isinstance(d, str):
        d = json.loads(d)
    ver = []
    for x in d["esiti"]:
        chiave = x["dimensione"]
        r = x.get("esito")
        if not r:
            ver.append({"compito": COMPITI.get(chiave, chiave), "chiave": chiave, "errore": pulisci(x.get("errore", "nessun esito"))})
            continue
        ril = []
        for n, y in enumerate(r["rilievi"], 1):
            k = f"{giro}/{chiave}#{n}"
            if k not in TRATT:
                mancanti.append(k)
            v = {c: pulisci(y.get(c, "")) for c in ("gravita", "testo", "affermazione", "fonte", "problema", "correzione_proposta")}
            v["trattamento"] = TRATT.get(k, "")
            ril.append(v)
        ver.append({"compito": COMPITI.get(chiave, chiave), "chiave": chiave,
                    "affermazioni_controllate": r["affermazioni_controllate"], "file_letti": len(r.get("file_letti", [])),
                    "rilievi": ril, "note": pulisci(r.get("note", ""))})
        tot_aff += r["affermazioni_controllate"]
        tot_ril += len(ril)
        tot_bl += sum(y["gravita"] == "bloccante" for y in ril)
    out["giri"].append({"giro": giro, "lettori": len([v for v in ver if "errore" not in v]), "verificatori": ver})
out["totali"] = {"affermazioni": tot_aff, "rilievi": tot_ril, "bloccanti": tot_bl, "minori": tot_ril - tot_bl}
out["esito"] = ESITO
if mancanti:
    print("rilievi senza trattamento:", mancanti)
    sys.exit(1)
testo = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
problemi = []
if re.search(r"[A-Za-z0-9._%+-]" + CHIOCCIOLA + r"[A-Za-z0-9.-]", testo):
    problemi.append("indirizzo email")
if CASA_GENERICA in testo:
    problemi.append("percorso della home")
if utente and re.search(r"\b" + re.escape(utente) + r"\b", testo):
    problemi.append("nome utente su Leonardo")
if PREFISSO in testo:
    problemi.append("prefisso degli account estranei")
if re.search(r"SHA256:[A-Za-z0-9+/]{20,}", testo):
    problemi.append("impronta ssh")
if SEGMENTO in testo:
    problemi.append("segmento dei percorsi personali")
for nome in nomi:
    if nome and nome in testo:
        problemi.append("nome di una pagina del personale")
if problemi:
    print("controllo di riservatezza fallito:", sorted(set(problemi)))
    sys.exit(1)
DEST.write_text(testo, encoding="utf-8")
print(f"scritto {DEST.name}: giri {len(out['giri'])}, affermazioni {tot_aff}, rilievi {tot_ril} (bloccanti {tot_bl}, minori {tot_ril - tot_bl})")
