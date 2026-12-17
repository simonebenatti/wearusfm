#!/usr/bin/env python3
"""Aspetta che la coda dell'utente su Leonardo sia VUOTA, rileggendo a ogni giro la scadenza del certificato ssh e gli avvisi
CINECA. E' la versione del 17/12/2026 di `aspetta_coda_vuota.py` (che resta com'era, con le sue prove): cambia solo il modo di
trattare il login chiuso da CINECA, e si aggiungono gli avvisi e l'uscita alla riapertura.

Serve agli scambi della campagna infra_storage_20261210 (firma dell'11/12; «Aspetta coda vuota», 14/12) e, con
--esci-alla-riapertura, ad accorgersi della riapertura del login per la catena firmata il 17/12 (decisione 3). Questo strumento
LEGGE soltanto: non invia, non cancella, non modifica nessun job. Quando esce e' Claude a rileggere lo stato e a decidere.

La lettura e' quella del cancello dello script firmato (`restore_scratch_to_work.sbatch`, funzione `queue_lines`):
  squeue -a -h -u "${USER:-$(id -un)}" -o '%i|%j|%T'
Come nel cancello, lo stato e' l'ultimo campo e un job che sta solo chiudendo (COMPLETING, confronto esatto) non conta. Ogni
altro job conta. Una riga senza la barra verticale rende la lettura non valida. Dopo la lettura il comando remoto stampa una
riga di chiusura: senza quella riga la lettura non vale. La coda vale come vuota solo dopo DUE letture vuote di fila, a 60
secondi una dall'altra.

Novita' del 17/12. Dalla sera del 16/12 CINECA ha sospeso l'accesso ai nodi di login (avviso del 16/12 alle 19:18:41 UTC). Dal
pomeriggio del 17/12 i nodi accettano di nuovo la connessione ma chiudono la sessione dopo aver accettato la chiave: ssh esce
con 255 e una sola riga, «Connection closed by <indirizzo> port 22». La versione del 14/12 lo conta fra i cinque errori e si
ferma dopo un'ora. Qui:
  - a ogni giro, anche senza certificato e prima di ssh, si leggono le ultime sei voci dell'elenco pubblico degli avvisi del
    sito CINECA HPC (il 17/12: cinque avvisi e una pagina del personale; nessun dato personale nella richiesta). Si esce con
    7 se una voce e' pubblicata dopo --ultimo-avviso o modificata dopo --ultima-modifica, o se l'avviso della sospensione non
    c'e' piu' o ha una data di modifica diversa da --sospensione-modificata;
  - la sessione chiusa dal nodo (codice 255, tutte le righe utili di stderr della forma «Connection closed by <x> port 22»,
    nessun altro segno di rifiuto) non conta fra gli errori e non azzera il conto, SOLO se gli avvisi del giro sono stati
    letti e sono invariati. Se non si sono potuti leggere conta come prima (verso sicuro: dopo cinque l'attesa si ferma);
  - se la sessione chiusa dura --avviso-dopo-ore ore di fila (12 di base) senza avvisi nuovi, si esce con 9: da ricontrollare
    (il silenzio non vuol dire per forza che la sospensione continua). Il conto delle ore riparte da capo dopo una lettura
    riuscita, un errore contato o un giro senza certificato; un errore di rete non lo interrompe;
  - con --esci-alla-riapertura la prima lettura riuscita fa uscire con 8 (login riaperto), qualunque sia la coda: con questa
    opzione il codice 0 (coda vuota, per gli scambi) non si vede mai, e dopo la riapertura l'attesa va rilanciata senza.
7 e 8 sono due modi di vedere la riapertura: un avviso nuovo arriva quasi sempre con la riapertura e ha la precedenza, perche'
si legge prima di ssh. In tutti e due i casi Claude rilegge avvisi e stato. Dopo una riapertura anche un 5 (cinque errori veri,
per esempio squeue che non risponde) puo' voler dire login aperto ma con un altro problema.
Un errore di RETE (nome non risolto, rete assente, connessione che non parte, che cade o che non risponde entro 120 secondi)
non conta fra i cinque e non azzera il conto, come prima. Un giro senza certificato valido azzera il conto.

Uso:  python3 -u aspetta_coda_vuota_20261217.py <file di uscita> [--ogni MINUTI] [--scadenza 2026-12-21T21:00:00]
          [--esci-alla-riapertura] [--ultimo-avviso 2026-12-16T19:23:45] [--ultima-modifica 2026-12-16T19:23:46]
          [--sospensione-modificata 2026-12-16T19:19:30] [--avviso-dopo-ore 12]
Senza un certificato ssh valido nell'agente non si tenta nessun accesso: si aspetta il rinnovo (lo fa solo Simone).
Codici d'uscita: 0 coda vuota (due letture); 3 scadenza raggiunta; 4 problema sulla chiave dell'host; 5 cinque errori senza
una lettura riuscita in mezzo, con un certificato valido; 7 avviso CINECA nuovo o modificato; 8 prima lettura riuscita (solo
con --esci-alla-riapertura); 9 sessione chiusa dal nodo da --avviso-dopo-ore ore di fila; 2 uso non valido; 10 giri di prova
esauriti; 1 eccezione non prevista (per esempio il disco del Mac pieno: il file di uscita non si scrive).
Nel file di uscita: una riga a ogni cambiamento. Per nome solo i job della linea 3 (CONTRAST-) e di questa campagna
(STORAGE-RESTORE); degli altri il numero. Certificato: solo l'ora di fine validita'. Un errore di ssh viene riportato con la
sua ultima riga (puo' nominare l'host): il file resta fuori dal repo, e prima di copiarlo fra le prove va riletto.
Le opzioni --ssh, --notizie, --certificati-da, --giri e --pausa-conferma servono solo alle prove. Usa le funzioni di
`aspetta_esito_job.py` (stessa cartella).
"""
import argparse
import datetime
import json
import math
import re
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
RETE = ("Could not resolve hostname", "Temporary failure in name resolution", "Network is unreachable", "Network is down",
        "Host is down", "No route to host", "Operation timed out", "Connection timed out", "Timeout, server not responding",
        "Broken pipe", TEMPO_SCADUTO)
RIFIUTO = ("Permission denied", "Connection closed by", "Connection reset", "Connection refused", "kex_exchange_identification",
           "Too many authentication failures", "Authentication failed")
RIFIUTO_ALTRI = tuple(k for k in RIFIUTO if k != "Connection closed by")
CHIUSO = re.compile(r"^Connection closed by \S+ port 22$")
# Avvisi CINECA: pagina pubblica dell'elenco degli ultimi avvisi (WordPress), la stessa letta a mano il 17/12.
NOTIZIE_URL = "https://www.hpc.cineca.it/wp-json/wp/v2/posts?per_page=6&_fields=date_gmt,modified_gmt,title,link"
NOTIZIE_CMD = ["curl", "-sL", "--max-time", "40", "-A", "Mozilla/5.0 (docs check)", NOTIZIE_URL]
SOSPENSIONE = ("https://www.hpc.cineca.it/newsletter/temporary-suspension-of-login-nodes-access-to-leonardo-and-pitagora-"
               "due-to-security-vulnerability/")
ULTIMO_AVVISO = "2026-12-16T19:23:45"           # la voce piu' recente letta il 17/12 alle 17:37:02 (EFGW, stessa sera)
ULTIMA_MODIFICA = "2026-12-16T19:23:46"         # la modifica piu' recente fra le sei voci lette il 17/12 alle 17:37:02
SOSPENSIONE_MODIFICATA = "2026-12-16T19:19:30"  # ultima modifica dell'avviso della sospensione letta il 17/12 alle 17:37:02
DATA = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


def errore_di_rete(rc, err, ultima):
    """True se l'errore e' di rete (non conta fra i cinque); `ultima` e' l'ultima riga utile di stderr."""
    if rc == 0 or any(k in err for k in RIFIUTO):
        return False
    return any(k in ultima for k in RETE)


def sessione_chiusa_dal_nodo(rc, err, utili):
    """True se il nodo ha accettato la connessione e l'ha chiusa, senza nessun altro segno di rifiuto."""
    return rc == 255 and bool(utili) and all(CHIUSO.match(x) for x in utili) and not any(k in err for k in RIFIUTO_ALTRI)


def leggi_notizie(cmd, ultimo, ultima_mod, modificata):
    """('invariate' | 'cambiate' | 'non lette', testo). Una sola lettura di una pagina pubblica, nessuna azione."""
    try:
        return _leggi_notizie(cmd, ultimo, ultima_mod, modificata)
    except Exception as e:  # rete di sicurezza: un guasto qui non deve fermare l'attesa (verso sicuro: «non lette»)
        return "non lette", f"eccezione {type(e).__name__}"


def _leggi_notizie(cmd, ultimo, ultima_mod, modificata):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60, stdin=subprocess.DEVNULL)
    except (subprocess.TimeoutExpired, OSError) as e:
        return "non lette", type(e).__name__
    if r.returncode != 0:
        return "non lette", f"codice {r.returncode}"
    try:
        voci = json.loads(r.stdout)
    except (ValueError, RecursionError):
        return "non lette", "risposta non JSON"
    if not isinstance(voci, list) or not voci:
        return "non lette", "elenco vuoto o non previsto"
    sosp = None
    for v in voci:
        if not isinstance(v, dict):
            return "non lette", "voce non prevista"
        data, mod, link = v.get("date_gmt"), v.get("modified_gmt"), v.get("link")
        titolo = v.get("title", {}).get("rendered", "?") if isinstance(v.get("title"), dict) else "?"
        if not (isinstance(data, str) and DATA.match(data) and isinstance(mod, str) and DATA.match(mod) and isinstance(link, str)):
            return "non lette", "voce senza data, data di modifica o indirizzo nel formato previsto"
        if data > ultimo:
            return "cambiate", f"avviso nuovo del {data} UTC: {str(titolo)[:160]} ({link[:200]})"
        if mod > ultima_mod:
            return "cambiate", f"voce modificata il {mod} UTC: {str(titolo)[:160]} ({link[:200]})"
        if link == SOSPENSIONE:
            sosp = mod
    if sosp is None:
        return "cambiate", "l'avviso della sospensione del 16/12 non e' piu' fra gli ultimi sei"
    if sosp != modificata:
        return "cambiate", f"l'avviso della sospensione del 16/12 e' stato modificato (ultima modifica {sosp} UTC)"
    return "invariate", (f"nessuna voce dopo il {ultimo} UTC, nessuna modifica dopo il {ultima_mod} UTC, "
                         "sospensione del 16/12 non modificata")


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
    righe = [x for x in out.split("\n") if x.strip()]
    if not righe or righe[-1] != FINE or righe.count(FINE) != 1:
        return None
    nomi, altri, chiudono = [], 0, 0
    for riga in righe[:-1]:
        p = riga.split("|")
        if len(p) < 2:
            return None  # riga che non e' della forma attesa: la lettura non vale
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
    ap.add_argument("--esci-alla-riapertura", action="store_true", help="esce con 8 alla prima lettura riuscita")
    ap.add_argument("--ultimo-avviso", default=ULTIMO_AVVISO, help="data UTC della voce CINECA piu' recente gia' letta")
    ap.add_argument("--ultima-modifica", default=ULTIMA_MODIFICA, help="data UTC della modifica piu' recente gia' letta")
    ap.add_argument("--avviso-dopo-ore", type=float, default=12.0, help="ore di sessione chiusa di fila dopo le quali uscire con 9")
    ap.add_argument("--sospensione-modificata", default=SOSPENSIONE_MODIFICATA,
                    help="data UTC dell'ultima modifica gia' letta dell'avviso della sospensione")
    ap.add_argument("--ssh", default=None, help="SOLO PROVA: comando al posto di `bash <questa cartella>/sshl.sh`")
    ap.add_argument("--notizie", default=None, help="SOLO PROVA: comando al posto di curl per gli avvisi CINECA")
    ap.add_argument("--certificati-da", type=Path, default=None, help="SOLO PROVA: file con l'uscita di `ssh-add -L`")
    ap.add_argument("--giri", type=int, default=0, help="SOLO PROVA: numero massimo di giri (0 = senza limite)")
    ap.add_argument("--pausa-conferma", type=float, default=60.0, help="SOLO PROVA: secondi fra le due letture vuote")
    o = ap.parse_args()
    if not math.isfinite(o.ogni) or o.ogni <= 0:
        print("uso non valido: --ogni maggiore di zero")
        return 2
    if (o.certificati_da or o.notizie) and not o.ssh:
        print("uso non valido: --certificati-da e --notizie solo insieme a --ssh (niente agente o avvisi finti con l'ssh vero)")
        return 2
    if not (DATA.match(o.ultimo_avviso) and DATA.match(o.ultima_modifica) and DATA.match(o.sospensione_modificata)):
        print("uso non valido: --ultimo-avviso, --ultima-modifica e --sospensione-modificata nella forma 2026-12-16T19:23:45 (UTC)")
        return 2
    if not math.isfinite(o.avviso_dopo_ore) or o.avviso_dopo_ore <= 0:
        print("uso non valido: --avviso-dopo-ore maggiore di zero")
        return 2
    wrapper = QUI / "sshl.sh"
    if o.ssh:
        ssh = shlex.split(o.ssh)
    elif wrapper.is_file():
        ssh = ["bash", str(wrapper)]
    else:
        print(f"uso non valido: manca il wrapper {wrapper}")
        return 2
    notizie = shlex.split(o.notizie) if o.notizie else NOTIZIE_CMD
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
        modo = "PROVA (comando ssh sostituito" + (", agente sostituito" if o.certificati_da else "") + \
               (", avvisi sostituiti)" if o.notizie else ")")
    else:
        modo = "vero (wrapper sshl.sh, certificati dall'agente, avvisi dal sito CINECA)"
    scrivi(f"attesa della coda vuota avviata (versione del 17/12): un giro ogni {o.ogni:g} minuti; scadenza {scadenza:%Y-%m-%d %H:%M:%S}; "
           f"modo {modo}; avvisi CINECA gia' letti: ultima voce {o.ultimo_avviso} UTC, ultima modifica {o.ultima_modifica} UTC, "
           f"sospensione modificata {o.sospensione_modificata} UTC; sessione chiusa: esce con 9 dopo {o.avviso_dopo_ore:g} ore di fila; "
           + ("esce con 8 alla prima lettura riuscita (il codice 0 non si vede); " if o.esci_alla_riapertura else "") + "solo letture")
    errori = giri = vuote = 0
    chiuso_dal = None  # inizio della serie di sessioni chiuse dal nodo (None: nessuna serie in corso)
    while True:
        st, testo_n = leggi_notizie(notizie, o.ultimo_avviso, o.ultima_modifica, o.sospensione_modificata)
        if st == "cambiate":
            scrivi(f"AVVISO CINECA NUOVO O MODIFICATO: {testo_n}; rileggere gli avvisi prima di qualunque invio")
            return 7
        nota("notizie", f"avvisi CINECA {'invariati' if st == 'invariate' else 'NON LETTI'}: {testo_n}")
        fino = a.certificato_valido_fino(o.certificati_da)
        pausa = o.ogni * 60
        if fino is None or (fino - a.adesso()).total_seconds() < a.MARGINE_S:
            errori = vuote = 0
            chiuso_dal = None
            nota("cert", "nessun certificato ssh valido nell'agente: nessun tentativo di login, aspetto il rinnovo")
        else:
            nota("cert", f"certificato ssh valido fino alle {fino:%Y-%m-%d %H:%M:%S}: riprendo le letture")
            rc, out, err = leggi_coda(ssh)
            r = riassunto(out) if rc == 0 else None
            if r is not None:
                errori = 0
                chiuso_dal = None
                ultime.pop("rete", None)    # un errore di rete dopo una lettura riuscita si scrive di nuovo
                ultime.pop("chiuso", None)  # anche una nuova chiusura dal nodo
                nota("coda", r[1])
                if o.esci_alla_riapertura:
                    scrivi(f"LOGIN RIAPERTO: prima lettura riuscita ({r[1]}); rileggere avvisi e stato prima di qualunque invio")
                    return 8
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
                if st == "invariate" and sessione_chiusa_dal_nodo(rc, err, utili):
                    if chiuso_dal is None:
                        chiuso_dal = a.adesso()
                    nota("chiuso", "accesso al login ancora chiuso: il nodo accetta la connessione e chiude la sessione (non conta fra "
                                   "gli errori finche' gli avvisi CINECA restano invariati; riprovo al prossimo giro)")
                    if (a.adesso() - chiuso_dal).total_seconds() >= o.avviso_dopo_ore * 3600:
                        scrivi(f"accesso al login chiuso da almeno {o.avviso_dopo_ore:g} ore di fila (dalle {chiuso_dal:%Y-%m-%d %H:%M:%S}) "
                               "senza avvisi nuovi: da ricontrollare")
                        return 9
                elif errore_di_rete(rc, err, motivo):
                    nota("rete", f"rete assente o connessione caduta (non conta fra gli errori, riprovo al prossimo giro): {motivo}")
                else:
                    errori += 1
                    chiuso_dal = None
                    ultime.pop("chiuso", None)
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
