#!/usr/bin/env python3
"""Aspetta, leggendo SOLO un file locale, la prima lettura riuscita dell'attesa della coda (aspetta_coda_vuota.py) dopo un'ora
data: e' il segno che il login di Leonardo ha riaperto. Nessuna connessione di rete, nessun ssh, nessun invio.

L'attesa della coda scrive una riga a ogni cambiamento; dopo un errore la prima lettura riuscita si scrive sempre (vedi
aspetta_coda_vuota.py). Qui si guardano solo le righe con l'ora uguale o successiva a <da>.

Uso: python3 aspetta_riapertura_20261217.py <file dell'attesa> <da, es. 2026-12-17T13:30:00> <scadenza> [secondi fra i controlli]
Codici d'uscita:
  0  lettura riuscita (riga «coda: ...» o «CODA VUOTA»): il login risponde di nuovo
  7  l'attesa segna un errore che non e' di rete (es. login rifiutato): il login potrebbe rispondere, da guardare
  4  l'attesa segna un problema sulla chiave dell'host
  5  l'attesa si e' fermata dopo cinque errori
  3  scadenza (di questo controllo o dell'attesa)
  6  il processo dell'attesa non c'e' piu'
"""
import datetime
import subprocess
import sys
import time
from pathlib import Path

f = Path(sys.argv[1])
da = datetime.datetime.fromisoformat(sys.argv[2])
scadenza = datetime.datetime.fromisoformat(sys.argv[3])
ogni = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0


def adesso():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def righe_nuove():
    out = []
    for r in f.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            t = datetime.datetime.strptime(r[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if t >= da:
            out.append(r)
    return out


def attesa_viva():
    r = subprocess.run(["pgrep", "-f", "aspetta_coda_vuota.py"], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() != ""


print(adesso(), "controllo il file", f, "dalle", da, "fino alle", scadenza, "ogni", ogni, "secondi; nessuna connessione", flush=True)
viste = 0
while datetime.datetime.now() < scadenza:
    nuove = righe_nuove()
    for r in nuove[viste:]:
        print(adesso(), "riga nuova:", r, flush=True)
        if "  coda: " in r or "CODA VUOTA" in r:
            print(adesso(), "LETTURA RIUSCITA: il login risponde di nuovo", flush=True)
            sys.exit(0)
        if "PROBLEMA SULLA CHIAVE" in r:
            sys.exit(4)
        if "mi fermo" in r:
            sys.exit(5)
        if "SCADENZA" in r:
            sys.exit(3)
        if "errore numero" in r:
            sys.exit(7)
    viste = len(nuove)
    if not attesa_viva():
        print(adesso(), "il processo dell'attesa della coda non c'e' piu'", flush=True)
        sys.exit(6)
    time.sleep(ogni)
print(adesso(), "SCADENZA del controllo", flush=True)
sys.exit(3)
