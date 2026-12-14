#!/usr/bin/env python3
"""Aspetta che la coda dell'utente su Leonardo sia VUOTA, rileggendo a ogni giro la scadenza del certificato ssh.

Serve agli scambi della campagna infra_storage_20261210: la firma dell'11/12 li ammette solo con la coda dell'utente vuota
(decisione di Simone del 14/12: «Aspetta coda vuota»). Questo strumento LEGGE soltanto: non invia, non cancella, non modifica
nessun job. Quando esce con 0 e' Claude a rileggere lo stato e a decidere l'invio.

La lettura e' quella del cancello dello script firmato (`restore_scratch_to_work.sbatch`, funzione `queue_lines`):
  squeue -a -h -u "${USER:-$(id -un)}" -o '%i|%j|%T'
Come nel cancello, lo stato e' l'ultimo campo e un job che sta solo chiudendo (COMPLETING, confronto esatto) non conta. Qui
non c'e' un job proprio da escludere e non ci sono prefissi di job estranei: ogni altro job conta. Una riga senza la barra
verticale, che il cancello ignorerebbe, qui rende la lettura non valida (piu' severo). Dopo la lettura il comando remoto stampa
una riga di chiusura: senza quella riga la lettura non vale (un'uscita troncata non e' una coda vuota).
La coda vale come vuota solo dopo DUE letture vuote di fila, a 60 secondi una dall'altra. E' una fotografia: fra la lettura
e l'invio puo' arrivare un job nuovo, e allora decide il cancello dello script (codice 3, nessun percorso cambia).

Uso:  python3 -u aspetta_coda_vuota.py <file di uscita> [--ogni MINUTI] [--scadenza 2026-12-21T21:00:00]
Senza un certificato ssh valido nell'agente non si tenta nessun accesso: si aspetta il rinnovo (lo fa solo Simone).
Codici d'uscita: 0 coda vuota (due letture); 3 scadenza raggiunta; 4 problema sulla chiave dell'host; 5 cinque errori
senza una lettura riuscita in mezzo, con un certificato valido (accesso rifiutato, lettura incompleta, riga non
prevista...); 2 uso non valido; 10 giri di prova esauriti. Un errore di RETE (nome non risolto, rete assente, connessione
che non parte, che cade o che non risponde entro 120 secondi: succede ai risvegli del Mac dalla sospensione) non conta
fra i cinque e non azzera il conto: si riprova al giro dopo. E' di rete solo se lo dice l'ultima riga di stderr (elenco
RETE, non completo) e nessuna riga porta un segno di rifiuto del nodo di login (elenco RIFIUTO): un rifiuto conta sempre,
e un errore di rete con un messaggio non previsto conta anche lui (verso sicuro: l'attesa si ferma, non dice mai «coda
vuota»). Un giro senza certificato valido azzera il conto.
Nel file di uscita: una riga a ogni cambiamento. Per nome solo i job della linea 3 (CONTRAST-) e di questa campagna
(STORAGE-RESTORE); degli altri il numero. Certificato: solo l'ora di fine validita'. Un errore di ssh viene riportato con
la sua ultima riga (puo' nominare l'host): il file resta fuori dal repo, e prima di copiarlo fra le prove va riletto.
Le opzioni --ssh, --certificati-da, --giri e --pausa-conferma servono solo alle prove. Usa le funzioni di
`aspetta_esito_job.py` (stessa cartella).
"""
import argparse
import datetime
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import aspetta_esito_job as a  # noqa: E402

FINE = "@@FINE_CODA"
REMOTO = "squeue -a -h -u \"${USER:-$(id -un)}\" -o '%i|%j|%T' && echo " + FINE
PER_NOME = ("CONTRAST-", "STORAGE-RESTORE")
TEMPO_SCADUTO = "nessuna risposta entro 120 secondi"
# Errori che nascono sul Mac o sulla strada (nome non risolto, rete assente, connessione che non parte o che cade a meta').
# Si cercano solo nell'ULTIMA riga utile di stderr.
RETE = ("Could not resolve hostname", "Temporary failure in name resolution", "Network is unreachable", "Network is down",
        "Host is down", "No route to host", "Operation timed out", "Connection timed out", "Timeout, server not responding",
        "Broken pipe", TEMPO_SCADUTO)
# Segni che il nodo di login ha visto il tentativo e lo ha respinto o chiuso: se compaiono in QUALUNQUE riga di stderr
# l'errore conta fra i cinque, anche quando l'ultima riga parla di una connessione caduta.
RIFIUTO = ("Permission denied", "Connection closed by", "Connection reset", "Connection refused", "kex_exchange_identification",
           "Too many authentication failures", "Authentication failed")


def errore_di_rete(rc, err, ultima):
    """True se l'errore e' di rete (non conta fra i cinque); `ultima` e' l'ultima riga utile di stderr."""
    if rc == 0 or any(k in err for k in RIFIUTO):
        return False
    return any(k in ultima for k in RETE)


def leggi_coda(ssh):
    """(codice, uscita, stderr): una sola lettura, nessuna azione."""
    try:
        r = subprocess.run([*ssh, REMOTO], capture_output=True, text=True, errors="replace", timeout=120, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, "", TEMPO_SCADUTO
    except OSError as e:
        return None, "", type(e).__name__
    return r.returncode, r.stdout, r.stderr


def riassunto(out):
    """None se la lettura non e' completa; altrimenti (quanti job fermano lo scambio, testo)."""
    # L'uscita arriva gia' con i fine riga normalizzati (subprocess in modo testo): qui non ci sono ritorni a capo «\r».
    righe = [x for x in out.split("\n") if x.strip()]
    if not righe or righe[-1] != FINE or righe.count(FINE) != 1:
        return None
    nomi, altri, chiudono = [], 0, 0
    for riga in righe[:-1]:
        p = riga.split("|")
        if len(p) < 2:
            return None  # riga che non e' della forma attesa: la lettura non vale
        # Come nel cancello (awk): stato = ultimo campo se i campi sono almeno tre e non e' vuoto, senno' RUNNING; il
        # confronto con COMPLETING e' esatto (uno stato con spazi attorno non e' COMPLETING: il job conta).
        stato = p[-1] if len(p) >= 3 and p[-1] != "" else "RUNNING"
        nome = "|".join(p[1:-1]) if len(p) >= 3 else p[1]
        if stato == "COMPLETING":
            chiudono += 1
            continue
        if nome.startswith(PER_NOME):
            nomi.append(f"{p[0]} {nome} ({stato.strip()})")
        else:
            altri += 1
    n = len(nomi) + altri
    testo = f"coda: {n} job che fermano uno scambio"
    if nomi:
        testo += "; " + ", ".join(sorted(nomi))
    if altri:
        testo += f"; altri: {altri}"
    if chiudono:
        testo += f"; in chiusura (non contano): {chiudono}"
    return n, testo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ogni", type=float, default=15.0, help="minuti fra i giri")
    ap.add_argument("--scadenza", type=a.ora_locale, default=None, help="ora locale oltre la quale uscire con 3 (predefinita: 8 ore dall'avvio)")
    ap.add_argument("--ssh", default=None, help="SOLO PROVA: comando al posto di `bash <questa cartella>/sshl.sh`")
    ap.add_argument("--certificati-da", type=Path, default=None, help="SOLO PROVA: file con l'uscita di `ssh-add -L`")
    ap.add_argument("--giri", type=int, default=0, help="SOLO PROVA: numero massimo di giri (0 = senza limite)")
    ap.add_argument("--pausa-conferma", type=float, default=60.0, help="SOLO PROVA: secondi fra le due letture vuote")
    o = ap.parse_args()
    if not math.isfinite(o.ogni) or o.ogni <= 0:
        print("uso non valido: --ogni maggiore di zero")
        return 2
    if o.certificati_da and not o.ssh:
        print("uso non valido: --certificati-da solo insieme a --ssh (un agente finto non si usa con l'ssh vero)")
        return 2
    wrapper = QUI / "sshl.sh"
    if o.ssh:
        ssh = shlex.split(o.ssh)
    elif wrapper.is_file():
        ssh = ["bash", str(wrapper)]
    else:
        print(f"uso non valido: manca il wrapper {wrapper}")
        return 2
    scadenza = o.scadenza or (a.adesso() + datetime.timedelta(hours=8))
    o.out.parent.mkdir(parents=True, exist_ok=True)

    def scrivi(testo):
        riga = f"{a.ts()}  {testo}"
        print(riga, flush=True)
        with o.out.open("a", encoding="utf-8") as f:
            f.write(riga + "\n")

    ultime = {}

    def nota(chiave, testo):
        if ultime.get(chiave) != testo:
            ultime[chiave] = testo
            scrivi(testo)

    if o.ssh:
        modo = "PROVA (comando ssh sostituito" + (", agente sostituito)" if o.certificati_da else ")")
    else:
        modo = "vero (wrapper sshl.sh, certificati dall'agente)"
    scrivi(f"attesa della coda vuota avviata: un giro ogni {o.ogni:g} minuti; scadenza {scadenza:%Y-%m-%d %H:%M:%S}; modo {modo}; solo letture")
    errori = giri = vuote = 0
    while True:
        fino = a.certificato_valido_fino(o.certificati_da)
        pausa = o.ogni * 60
        if fino is None or (fino - a.adesso()).total_seconds() < a.MARGINE_S:
            errori = vuote = 0
            nota("cert", "nessun certificato ssh valido nell'agente: nessun tentativo di login, aspetto il rinnovo")
        else:
            nota("cert", f"certificato ssh valido fino alle {fino:%Y-%m-%d %H:%M:%S}: riprendo le letture")
            rc, out, err = leggi_coda(ssh)
            r = riassunto(out) if rc == 0 else None
            if r is not None:
                errori = 0
                ultime.pop("rete", None)  # un errore di rete dopo una lettura riuscita si scrive di nuovo
                nota("coda", r[1])
                if r[0] == 0:
                    vuote += 1
                    if vuote >= 2:
                        scrivi("CODA VUOTA in due letture di fila: rileggere lo stato prima di qualunque invio")
                        return 0
                    pausa = o.pausa_conferma  # seconda lettura a breve, per conferma
                else:
                    vuote = 0
            else:
                vuote = 0
                ultime.pop("coda", None)  # la prossima lettura riuscita si scrive anche se uguale all'ultima
                if any(k in err for k in a.CHIAVE):
                    scrivi("PROBLEMA SULLA CHIAVE DELL'HOST: nessuna chiave accettata, mi fermo")
                    return 4
                utili = [x.strip() for x in err.splitlines() if x.strip() and not x.startswith("**")]
                motivo = utili[-1][:200] if utili else ("lettura incompleta o riga non prevista" if rc == 0 else "nessun messaggio")
                if errore_di_rete(rc, err, motivo):
                    nota("rete", f"rete assente o connessione caduta (non conta fra gli errori, riprovo al prossimo giro): {motivo}")
                else:
                    errori += 1
                    scrivi(f"errore numero {errori} senza una lettura riuscita in mezzo (codice {rc}): {motivo}")
                    if errori >= a.ERRORI_MAX:
                        scrivi(f"{a.ERRORI_MAX} errori senza una lettura riuscita in mezzo, con un certificato valido: mi fermo")
                        return 5
        if a.adesso() >= scadenza:
            scrivi(f"SCADENZA raggiunta senza coda vuota (ultima lettura: {ultime.get('coda', 'nessuna')})")
            return 3
        giri += 1
        if o.giri and giri >= o.giri:
            scrivi(f"giri di prova esauriti ({giri})")
            return 10
        time.sleep(pausa)


if __name__ == "__main__":
    sys.exit(main())
