#!/usr/bin/env python3
"""Scrive nel repo l'esito della rilettura del 17/12/2026 pomeriggio (prove, attesa della coda del 17/12, voci), dal journal del
workflow, senza percorsi assoluti del Mac, senza il nome utente su Leonardo e senza nomi di persone. Il nome utente si legge da un
file locale fuori dal repo (~/wearusfm_local/utente_leonardo.txt); il nome della persona della pagina del personale si legge
dalla copia locale degli avvisi. Se dopo le sostituzioni resta uno di questi dati, o un indirizzo di posta, o un'impronta, non
scrive nulla ed esce con 1.
Uso: scrivi_rilettura_attesa_20261217.py <journal.jsonl> <avvisi locali .json> <file di destinazione>"""
import json
import re
import sys
from pathlib import Path

SOSTITUZIONI = [
    ("/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210/firma_20261217/", "F/"),
    ("/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/", "R/"),
    ("/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/", "L/"),
    ("/Users/simonebenatti/wearusfm_local/logs/", "~/wearusfm_local/logs/"),
    ("/Users/simonebenatti/", "~/"),
    ("CNHPC" + "_", "CNHPC(trattino basso)"),  # solo il nome del modello citato dai revisori; scritto spezzato per il controllo
]
# compito riconosciuto dal contenuto delle note, non dall'ordine nel journal
RICONOSCI = [("Cercato in ciascuno", "riservatezza"), ("Coerenza con la catena firmata", "voci"),
             ("Docstring contro codice", "strumento")]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
IMPRONTA = re.compile(r"SHA256:[A-Za-z0-9+/=]{8,}")

f_utente = Path.home() / "wearusfm_local" / "utente_leonardo.txt"
utente = f_utente.read_text(encoding="utf-8").strip() if f_utente.is_file() else ""
if not utente:
    print("manca il file del nome utente: non scrivo nulla", file=sys.stderr)
    sys.exit(1)
persone = []  # (nome, slug) delle pagine del personale fra gli avvisi
for v in json.load(open(sys.argv[2], encoding="utf-8")):
    link = v.get("link", "") if isinstance(v, dict) else ""
    m = re.search(r"/staff/([^/]+)/", link)
    if m:
        persone.append((str((v.get("title") or {}).get("rendered", "")).strip(), m.group(1)))


def pulisci(x):
    if isinstance(x, str):
        for a, b in SOSTITUZIONI:
            x = x.replace(a, b)
        x = re.sub(r"/staff/[^/\s\"']+/", "/staff/<omesso>/", x)
        for nome, slug in persone:
            if nome:
                x = re.sub(re.escape(nome), "<nome di una persona>", x, flags=re.IGNORECASE)
            x = re.sub(re.escape(slug), "<omesso>", x, flags=re.IGNORECASE)
        x = re.sub(r"\b" + re.escape(utente) + r"\b", "<utente>", x, flags=re.IGNORECASE)
        return x
    if isinstance(x, list):
        return [pulisci(v) for v in x]
    if isinstance(x, dict):
        return {k: pulisci(v) for k, v in x.items()}
    return x


def compito(r):
    t = json.dumps(r, ensure_ascii=False)
    trovati = [c for chiave, c in RICONOSCI if chiave in t]
    if len(trovati) != 1:
        print(f"compito non riconosciuto ({trovati}): non scrivo nulla", file=sys.stderr)
        sys.exit(1)
    return trovati[0]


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
if sorted(x["compito"] for x in conteggi) != sorted(c for _, c in RICONOSCI):
    print("i tre compiti non ci sono tutti, una volta ciascuno: non scrivo nulla", file=sys.stderr)
    sys.exit(1)
uscita = {
    "nota": ("Rilettura in sola lettura del 17/12/2026 pomeriggio, prima del commit: tre verificatori fact-checker (solo Read) "
             "sulle prove nuove della cartella firma_20261217, sull'attesa della coda del 17/12 e sulla sua prova, sulle due voci "
             "del registro e sulla guida. Compiti: 'riservatezza' (dati personali e riservati nei file da committare), 'voci' "
             "(voci e guida contro le prove), 'strumento' (codice dell'attesa contro la sua descrizione e la versione del 14/12). "
             "I verificatori hanno letto la prima versione dell'attesa, avviata alle 17:44:59; tutti i rilievi sono stati trattati "
             "prima del commit e nel repo c'e' la versione corretta, avviata alle 17:57:23. Nome utente su Leonardo e nomi di "
             "persone omessi. R/ = radice del worktree, F/ = cartella firma_20261217, L/ = ~/wearusfm_local/scratch_plan_20261210."),
    "verificatori": len(risultati),
    "affermazioni_controllate": sum(x["controllate"] or 0 for x in conteggi),
    "conteggi": conteggi,
    "rilievi": rilievi,
    "note": [{"compito": compito(r), "note": r.get("note", "")} for r in risultati],
}
testo = json.dumps(pulisci(uscita), ensure_ascii=False, indent=1) + "\n"
resta = [n for n in ["email" if EMAIL.search(testo) else "", "impronta" if IMPRONTA.search(testo) else "",
                     "utente" if re.search(r"\b" + re.escape(utente) + r"\b", testo, re.IGNORECASE) else "",
                     "percorso del Mac" if re.search(r"/Users/[A-Za-z0-9._-]+/", testo) else ""] if n]
resta += ["persona" for nome, slug in persone if (nome and nome.lower() in testo.lower()) or slug.lower() in testo.lower()]
if resta:
    print(f"restano dati da omettere {resta}: non scrivo nulla", file=sys.stderr)
    sys.exit(1)
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write(testo)
print(len(risultati), "verificatori;", uscita["affermazioni_controllate"], "affermazioni;",
      sum(x["bloccanti"] for x in conteggi), "bloccanti;", len(rilievi), "rilievi in tutto;",
      [(x["compito"], x["controllate"], x["rilievi"]) for x in conteggi], "; pagine del personale omesse:", len(persone))
