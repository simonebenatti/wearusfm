#!/usr/bin/env python3
"""Aspetta la fine di un job SLURM di Leonardo rileggendo A OGNI GIRO la scadenza del certificato ssh nell'agente.

Motivo: il certificato dura 12 ore e lo rinnova solo Simone. Con il certificato scaduto (o assente) NON si tenta nessun
login: un accesso rifiutato ogni pochi minuti per ore non serve a niente. Si aspetta che nell'agente ne compaia uno valido.
Con un certificato valido: una sola lettura `sacct` via ssh, con il wrapper `sshl.sh` (BatchMode, nessun ProxyCommand,
nessuna connessione condivisa nuova, una chiave dell'host nuova o cambiata NON viene accettata).
Nessuna azione sui job: non cancella, non risottomette, non modifica; sul nodo di login esegue solo `sacct`.

Uso:
  python3 -u aspetta_esito_job.py <job id> <file di uscita> [--ogni MINUTI] [--scadenza 2026-12-13T07:00:00]
La scadenza e' un'ora locale del Mac, senza fuso. Senza --scadenza vale 24 ore dall'avvio. Alla scadenza si fa ancora un
giro, poi si esce.
Codici d'uscita:
  0  job in uno stato finale (qualunque: COMPLETED, FAILED, CANCELLED, TIMEOUT, NODE_FAIL...): va letto l'esito
  3  scadenza raggiunta, job non ancora finito
  4  problema sulla chiave dell'host (nessuna chiave viene accettata)
  5  cinque errori ssh di fila con un certificato valido (rete, accesso rifiutato, nodo di login che non risponde);
     una lettura riuscita o un giro senza certificato (cioe' un rinnovo) fanno ripartire il conto
  6  dodici letture riuscite in cui `sacct` non conosce il job, senza in mezzo una lettura che lo trovi
  2  uso non valido;  10 giri di prova esauriti (solo con --giri);  1 errore non previsto (eccezione di Python, per
     esempio il file di uscita che non si puo' scrivere)
Stati: sono finali quelli della pagina di manuale di `sacct` (elenco FINALI qui sotto). NODE_FAIL e PREEMPTED contano come
finali anche se SLURM puo' rimettere in coda un job: uscire prima vuol dire solo leggere l'esito prima. Uno stato che non
conosco viene scritto nel file come «stato non previsto» e trattato come non finale (si arriva alla scadenza, codice 3).
Nel file di uscita: una riga a ogni cambiamento (stato del job; certificato valido fino a / assente). Mai seriali, chiavi o
identita': del certificato si scrive solo l'ora di fine validita'. Un errore di ssh viene riportato con la sua ultima riga
(puo' nominare l'host): il file resta fuori dal repo, e prima di copiarlo fra le prove va riletto.
Limiti dichiarati:
- del certificato si guarda solo che nell'agente ce ne sia uno a tempo, valido adesso: non da chi e' firmato ne' per chi
  vale, e non si sa se ssh usera' proprio quello (dipende dalla sua configurazione). Nel caso peggiore il server rifiuta un
  accesso per giro e dopo cinque ci si ferma (codice 5);
- il margine (90 s) e' piu' lungo del tempo massimo di connessione del wrapper (30 s), che pero' non limita
  l'autenticazione: di norma si entra con un certificato ancora valido, ma non e' una garanzia stretta;
- le ore sono locali e senza fuso: nella notte di un cambio dell'ora il margine puo' sbagliare di un'ora;
- una risposta che non arriva entro 120 secondi conta come un errore ssh.
Le opzioni --ssh, --certificati-da e --giri servono solo alle prove: la prima riga del file di uscita dice se sono in uso.
"""
import argparse
import datetime
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

QUI = Path(__file__).resolve().parent
FINALI = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
IN_CORSO = {"PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "COMPLETING", "CONFIGURING", "ASSENTE"}
CHIAVE = ("REMOTE HOST IDENTIFICATION HAS CHANGED", "Host key verification failed", "host key is known", "POSSIBLE DNS SPOOFING")
MARGINE_S = 90        # non si parte con una lettura se il certificato scade entro questo tempo
ERRORI_MAX = 5        # errori ssh di fila, con un certificato valido, dopo i quali ci si ferma (codice 5)
ASSENTE_MAX = 12      # letture riuscite senza il job in sacct dopo le quali ci si ferma (codice 6)
# Lo stato viene subito dopo l'id: un «|» nel nome del job (o nel motivo) non lo puo' spostare. Il nome e' l'ultimo campo.
CAMPI = "JobID,State,Elapsed,ExitCode,Reason,JobName%80"
VALIDO = re.compile(r"^\s*Valid: from (\S+) to (\S+)\s*$", re.M)


def adesso():
    return datetime.datetime.now()


def ts():
    return adesso().strftime("%Y-%m-%d %H:%M:%S")


def ora_locale(testo):
    t = datetime.datetime.fromisoformat(testo)
    if t.tzinfo is not None:
        raise argparse.ArgumentTypeError("la scadenza e' un'ora locale, senza fuso (per esempio 2026-12-13T07:00:00)")
    return t


def righe_agente(finto):
    """Uscita di `ssh-add -L` (una chiave o un certificato per riga); lista vuota se l'agente e' vuoto o non risponde."""
    if finto is not None:
        try:
            return finto.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
    try:
        r = subprocess.run(["ssh-add", "-L"], capture_output=True, text=True, errors="replace", timeout=20, stdin=subprocess.DEVNULL)
    except (subprocess.TimeoutExpired, OSError):
        return []
    return r.stdout.splitlines() if r.returncode == 0 else []


def certificato_valido_fino(finto=None):
    """Fine di validita' piu' lontana fra i certificati dell'agente validi ADESSO; None se non ce n'e' nessuno."""
    migliore = None
    ora = adesso()
    for riga in righe_agente(finto):
        if "-cert-v01@openssh.com" not in riga:
            continue
        try:
            k = subprocess.run(["ssh-keygen", "-L", "-f", "/dev/stdin"], input=riga + "\n", capture_output=True, text=True, errors="replace", timeout=20)
        except (subprocess.TimeoutExpired, OSError):
            continue
        trovate = VALIDO.findall(k.stdout)
        if len(trovate) != 1:
            continue  # nessuna riga (per esempio «Valid: forever») o piu' di una (testo estraneo): non lo si usa come prova
        try:
            da, a = datetime.datetime.fromisoformat(trovate[0][0]), datetime.datetime.fromisoformat(trovate[0][1])
        except ValueError:
            continue
        if da.tzinfo is not None or a.tzinfo is not None:
            continue
        if da <= ora < a and (migliore is None or a > migliore):
            migliore = a
    return migliore


def leggi_job(ssh, job):
    """(codice, righe di sacct, stderr): una sola lettura, nessuna azione."""
    remoto = f"sacct -j {job} -X -n -P -o {CAMPI}"
    try:
        r = subprocess.run([*ssh, remoto], capture_output=True, text=True, errors="replace", timeout=120, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, "", "nessuna risposta entro 120 secondi"
    except OSError as e:
        return None, "", type(e).__name__
    return r.returncode, r.stdout, r.stderr


def voce(out, job):
    for riga in out.splitlines():
        p = riga.split("|")
        if len(p) >= 6 and p[0] == job:
            stato = p[1].split()[0].rstrip("+") if p[1].strip() else "?"  # «CANCELLED by 123» -> CANCELLED
            return {"stato": stato, "durata": p[2], "codice": p[3], "motivo": p[4].strip(), "nome": "|".join(p[5:])}
    return {"nome": "", "stato": "ASSENTE", "durata": "", "codice": "", "motivo": ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("out", type=Path)
    ap.add_argument("--ogni", type=float, default=5.0, help="minuti fra i giri")
    ap.add_argument("--scadenza", type=ora_locale, default=None, help="ora locale oltre la quale uscire con 3 (predefinita: 24 ore dall'avvio)")
    ap.add_argument("--ssh", default=None, help="SOLO PROVA: comando al posto di `bash <questa cartella>/sshl.sh`")
    ap.add_argument("--certificati-da", type=Path, default=None, help="SOLO PROVA: file con l'uscita di `ssh-add -L` al posto dell'agente")
    ap.add_argument("--giri", type=int, default=0, help="SOLO PROVA: numero massimo di giri (0 = senza limite)")
    a = ap.parse_args()
    if not re.fullmatch(r"[0-9]+", a.job) or not math.isfinite(a.ogni) or a.ogni <= 0:
        print("uso non valido: job id numerico e --ogni maggiore di zero")
        return 2
    wrapper = QUI / "sshl.sh"
    if a.ssh:
        ssh = shlex.split(a.ssh)
    elif wrapper.is_file():
        ssh = ["bash", str(wrapper)]
    else:
        print(f"uso non valido: manca il wrapper {wrapper}")
        return 2
    scadenza = a.scadenza or (adesso() + datetime.timedelta(hours=24))
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def scrivi(testo):
        riga = f"{ts()}  {testo}"
        print(riga, flush=True)
        with a.out.open("a", encoding="utf-8") as f:
            f.write(riga + "\n")

    ultime = {}

    def nota(chiave, testo):  # scrive solo quando il testo di quella chiave cambia
        if ultime.get(chiave) != testo:
            ultime[chiave] = testo
            scrivi(testo)

    modo = "PROVA (comando ssh o agente sostituiti)" if (a.ssh or a.certificati_da) else "vero (wrapper sshl.sh, certificati dall'agente)"
    scrivi(f"attesa avviata: job {a.job}; un giro ogni {a.ogni:g} minuti; scadenza {scadenza:%Y-%m-%d %H:%M:%S}; modo {modo}")
    errori = assenti = giri = 0
    while True:
        fino = certificato_valido_fino(a.certificati_da)
        if fino is None or (fino - adesso()).total_seconds() < MARGINE_S:
            errori = 0  # gli errori contano «di fila con un certificato valido»: dopo un rinnovo il conto riparte
            nota("cert", "nessun certificato ssh valido nell'agente: nessun tentativo di login, aspetto il rinnovo")
        else:
            nota("cert", f"certificato ssh valido fino alle {fino:%Y-%m-%d %H:%M:%S}: riprendo le letture")
            rc, out, err = leggi_job(ssh, a.job)
            if rc == 0:
                errori = 0
                v = voce(out, a.job)
                nota("job", f"{a.job}  {v['stato']:<14} {v['durata'] or '-':>9}  exit {v['codice'] or '-':<5} {v['motivo'] or '-':<24} {v['nome']}")
                if v["stato"] in FINALI:
                    scrivi(f"FINITO: job {a.job} in stato {v['stato']} (codice {v['codice']}): leggere l'esito")
                    return 0
                if v["stato"] not in IN_CORSO:
                    nota("ignoto", f"stato non previsto «{v['stato']}»: lo tratto come non finale e continuo")
                assenti = assenti + 1 if v["stato"] == "ASSENTE" else 0
                if assenti >= ASSENTE_MAX:
                    scrivi(f"{ASSENTE_MAX} letture di fila in cui sacct non conosce il job {a.job}: mi fermo")
                    return 6
            else:
                if any(k in err for k in CHIAVE):
                    scrivi("PROBLEMA SULLA CHIAVE DELL'HOST: nessuna chiave accettata, mi fermo")
                    return 4
                errori += 1
                utili = [x.strip() for x in err.splitlines() if x.strip() and not x.startswith("**")]
                scrivi(f"errore ssh numero {errori} di fila (codice {rc}): {utili[-1][:200] if utili else 'nessun messaggio'}")
                if errori >= ERRORI_MAX:
                    scrivi(f"{ERRORI_MAX} errori ssh di fila con un certificato valido: mi fermo")
                    return 5
        if adesso() >= scadenza:
            scrivi(f"SCADENZA raggiunta: job {a.job} non ancora in uno stato finale (ultima lettura: {ultime.get('job', 'nessuna')})")
            return 3
        giri += 1
        if a.giri and giri >= a.giri:
            scrivi(f"giri di prova esauriti ({giri})")
            return 10
        time.sleep(a.ogni * 60)


if __name__ == "__main__":
    sys.exit(main())
