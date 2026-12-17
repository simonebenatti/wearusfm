#!/usr/bin/env python3
"""Prova di aspetta_riapertura_20261217.py su file finti (nessuna connessione). Serve il processo vero dell'attesa della coda
in esecuzione (il controllo lo cerca con pgrep). Uso: python3 prova_aspetta_riapertura_20261217.py <cartella temporanea>"""
import datetime
import subprocess
import sys
import time
from pathlib import Path

QUI = Path(__file__).resolve().parent
T = Path(sys.argv[1])
T.mkdir(parents=True, exist_ok=True)
VECCHIE = ("2026-12-16 19:16:31  coda: 1 job che fermano uno scambio; 110748 X (PENDING)\n"
           "2026-12-16 20:18:33  rete assente o connessione caduta (non conta fra gli errori, riprovo al prossimo giro): nessuna risposta entro 120 secondi\n"
           "2026-12-17 08:53:35  certificato ssh valido fino alle 2026-12-17 20:42:04: riprendo le letture\n")


def ts(dt=0):
    return (datetime.datetime.now() + datetime.timedelta(seconds=dt)).strftime("%Y-%m-%d %H:%M:%S")


def caso(nome, riga, atteso, da_off=-5, scad_off=20):
    f = T / f"{nome}.txt"
    f.write_text(VECCHIE, encoding="utf-8")
    da = (datetime.datetime.now() + datetime.timedelta(seconds=da_off)).isoformat(timespec="seconds")
    scad = (datetime.datetime.now() + datetime.timedelta(seconds=scad_off)).isoformat(timespec="seconds")
    p = subprocess.Popen([sys.executable, "-I", str(QUI / "aspetta_riapertura_20261217.py"), str(f), da, scad, "1"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(2.5)
    if p.poll() is not None:
        print(f"{nome}: uscito troppo presto con {p.returncode}: NO")
        return False
    if riga is not None:
        with f.open("a", encoding="utf-8") as h:
            h.write(f"{ts()}  {riga}\n")
    try:
        out, _ = p.communicate(timeout=40)
    except subprocess.TimeoutExpired:
        p.kill()
        print(f"{nome}: non esce: NO")
        return False
    ok = p.returncode == atteso
    print(f"{nome}: uscita {p.returncode}, attesa {atteso}: {'si' if ok else 'NO'}")
    if not ok:
        print(out)
    return ok


risultati = [
    caso("lettura_riuscita", "coda: 2 job che fermano uno scambio; 110748 X (RUNNING); altri: 1", 0),
    caso("coda_vuota", "CODA VUOTA in due letture di fila: rileggere lo stato prima di qualunque invio", 0),
    caso("chiave", "PROBLEMA SULLA CHIAVE DELL'HOST: nessuna chiave accettata, mi fermo", 4),
    caso("cinque_errori", "5 errori senza una lettura riuscita in mezzo, con un certificato valido: mi fermo", 5),
    caso("errore", "errore numero 1 senza una lettura riuscita in mezzo (codice 255): Permission denied (publickey).", 7),
    caso("scadenza_attesa", "SCADENZA raggiunta senza coda vuota (ultima lettura: nessuna)", 3),
    caso("rete_di_nuovo", "rete assente o connessione caduta (non conta fra gli errori, riprovo al prossimo giro): Connection refused", 3, scad_off=6),
    caso("solo_righe_vecchie", None, 3, scad_off=5),
    caso("certificato_scaduto", "nessun certificato ssh valido nell'agente: nessun tentativo di login, aspetto il rinnovo", 3, scad_off=6),
]
print(f"{sum(risultati)} casi come attesi su {len(risultati)}")
sys.exit(0 if all(risultati) else 1)
