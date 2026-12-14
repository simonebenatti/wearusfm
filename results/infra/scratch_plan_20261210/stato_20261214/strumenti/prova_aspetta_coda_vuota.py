#!/usr/bin/env python3
"""Prova di `aspetta_coda_vuota.py` con un ssh FINTO: nessun contatto con Leonardo, nessun job. I casi con certificato
leggono i certificati dell'agente vero in un file temporaneo (mai stampati): serve un certificato valido nell'agente.
Il caso senza certificato usa un file vuoto.

Uso: python3 prova_aspetta_coda_vuota.py     (crea e toglie una cartella temporanea)
Casi: coda con un job della linea 3 (non esce con 0); coda vuota (due letture, codice 0); solo job in chiusura (vale come
vuota); uscita troncata senza la riga di chiusura (errore, mai «vuota»); squeue che fallisce; riga non prevista; chiave
dell'host cambiata (codice 4); nessun certificato (nessuna chiamata a ssh); un job poi nessuno (0 solo dopo due vuote di fila);
vuota poi di nuovo un job (il conto delle vuote riparte); job di altri (solo il numero); rete assente o connessione caduta
(non conta fra gli errori, non vale come lettura vuota, non azzera il conto dei rifiuti); accesso rifiutato (codice 5), anche
quando e' seguito da una connessione caduta o quando il nodo azzera la connessione allo scambio delle chiavi; nome del job
con la barra verticale; riga con due soli campi; job array; job di questa campagna; riga di chiusura ripetuta o con uno
spazio in coda; stato con uno spazio in coda; agente finto senza ssh finto (rifiutato, codice 2).
Non provato qui: la risposta che non arriva entro 120 secondi. Un ritorno a capo «\\r» nell'uscita non si puo' provare: lo
strumento legge l'uscita in modo testo e i fine riga gli arrivano gia' normalizzati.
"""
import datetime
import subprocess
import sys
import tempfile
from pathlib import Path

QUI = Path(__file__).resolve().parent
STRUMENTO = QUI / "aspetta_coda_vuota.py"
FINE = "@@FINE_CODA"
ok_tot = male_tot = 0


def caso(nome, uscite, atteso, attese_nel_log=(), vietate_nel_log=(), cert=True, giri=6, chiamate_attese=None):
    """uscite: lista di (stdout, stderr, codice) rese dal finto ssh, una per chiamata (l'ultima si ripete)."""
    global ok_tot, male_tot
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for i, (out, err, rc) in enumerate(uscite):
            (d / f"out{i}").write_text(out, encoding="utf-8")
            (d / f"err{i}").write_text(err, encoding="utf-8")
            (d / f"rc{i}").write_text(str(rc), encoding="utf-8")
        finto = d / "ssh_finto.sh"
        finto.write_text(
            "#!/bin/bash\n"
            f"d={d}\n"
            'n=$(cat "$d/n" 2>/dev/null || echo 0)\n'
            'echo $((n + 1)) > "$d/n"\n'
            f"u={len(uscite) - 1}\n"
            'if [ "$n" -gt "$u" ]; then n=$u; fi\n'
            'printf "%s\\n" "$*" >> "$d/comandi"\n'
            'cat "$d/out$n"; cat "$d/err$n" >&2; exit "$(cat "$d/rc$n")"\n', encoding="utf-8")
        agente = d / "agente.txt"
        if cert:
            # un certificato finto non si puo' costruire senza chiavi: si usa quello vero dell'agente, letto e mai stampato
            vero = subprocess.run(["ssh-add", "-L"], capture_output=True, text=True).stdout
            agente.write_text(vero, encoding="utf-8")
        else:
            agente.write_text("", encoding="utf-8")
        log = d / "log.txt"
        r = subprocess.run([sys.executable, "-u", str(STRUMENTO), str(log), "--ogni", "0.001", "--pausa-conferma", "0.05",
                            "--ssh", f"bash {finto}", "--certificati-da", str(agente), "--giri", str(giri),
                            "--scadenza", (datetime.datetime.now() + datetime.timedelta(hours=1)).isoformat(timespec="seconds")],
                           capture_output=True, text=True)
        testo = log.read_text(encoding="utf-8") if log.is_file() else ""
        chiamate = int((d / "n").read_text()) if (d / "n").is_file() else 0
        comandi = (d / "comandi").read_text(encoding="utf-8") if (d / "comandi").is_file() else ""
        bene = r.returncode == atteso and all(x in testo for x in attese_nel_log) and not any(x in testo for x in vietate_nel_log)
        if chiamate_attese is not None:
            bene = bene and chiamate == chiamate_attese
        # il comando remoto deve essere sempre e solo la lettura della coda
        bene = bene and all(riga.startswith("squeue -a -h -u ") and riga.endswith("&& echo " + FINE) for riga in comandi.splitlines())
        print(("ok      " if bene else "FALLITO ") + f"{nome}: codice {r.returncode} (atteso {atteso}), chiamate al finto ssh {chiamate}")
        if not bene:
            print(testo)
        if bene:
            ok_tot += 1
        else:
            male_tot += 1


L3 = "67014911|CONTRAST-LONG-C0-19618-20261203|PENDING\n"
caso("un job della linea 3 in coda", [(L3 + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 1 job che fermano uno scambio", "CONTRAST-LONG-C0-19618-20261203 (PENDING)"), vietate_nel_log=("CODA VUOTA",))
caso("coda vuota", [(FINE + "\n", "", 0)], 0, attese_nel_log=("coda: 0 job che fermano uno scambio", "CODA VUOTA in due letture"),
     chiamate_attese=2)
caso("solo un job in chiusura", [("1|x|COMPLETING\n" + FINE + "\n", "", 0)], 0, attese_nel_log=("in chiusura (non contano): 1", "CODA VUOTA"))
caso("uscita troncata (manca la riga di chiusura)", [("", "", 0)], 5, attese_nel_log=("lettura incompleta",), vietate_nel_log=("CODA VUOTA", "coda: 0"))
caso("squeue fallisce", [("", "slurm_load_jobs error: Unable to contact slurm controller\n", 1)], 5,
     attese_nel_log=("Unable to contact",), vietate_nel_log=("CODA VUOTA", "coda: 0"))
caso("riga non prevista", [("testo strano senza barre\n" + FINE + "\n", "", 0)], 5, vietate_nel_log=("CODA VUOTA", "coda: 0"))
caso("chiave dell'host cambiata", [("", "@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @\nHost key verification failed.\n", 255)], 4,
     attese_nel_log=("PROBLEMA SULLA CHIAVE",), vietate_nel_log=("CODA VUOTA",), chiamate_attese=1)
caso("nessun certificato", [(FINE + "\n", "", 0)], 10, cert=False, attese_nel_log=("nessun certificato ssh valido",),
     vietate_nel_log=("CODA VUOTA", "coda:"), chiamate_attese=0, giri=3)
caso("un job, poi nessuno", [(L3 + FINE + "\n", "", 0), (FINE + "\n", "", 0)], 0,
     attese_nel_log=("coda: 1 job", "coda: 0 job", "CODA VUOTA"), chiamate_attese=3)
caso("vuota, poi un job, poi vuota due volte", [(FINE + "\n", "", 0), (L3 + FINE + "\n", "", 0), (FINE + "\n", "", 0)], 0,
     attese_nel_log=("CODA VUOTA",), chiamate_attese=4)
caso("job di altri (solo il numero, mai il nome)", [("5|progetto_x_prova|RUNNING\n6|altro|PENDING\n" + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 2 job che fermano uno scambio; altri: 2",), vietate_nel_log=("progetto_x_prova", "CODA VUOTA"))
VUOTA = (FINE + "\n", "", 0)
RETE_KO = ("", "ssh: Could not resolve hostname nodo.esempio: nodename nor servname provided, or not known\n", 255)
CADUTA = ("", "client_loop: send disconnect: Broken pipe\n", 255)
RIFIUTO = ("", "Permission denied (publickey).\n", 255)
caso("rete assente sette volte (non conta fra gli errori)", [RETE_KO], 10, giri=7, chiamate_attese=7,
     attese_nel_log=("rete assente o connessione caduta",), vietate_nel_log=("mi fermo", "errore numero", "CODA VUOTA", "coda:"))
caso("connessione caduta sei volte (non conta fra gli errori)", [CADUTA], 10, chiamate_attese=6,
     attese_nel_log=("rete assente o connessione caduta",), vietate_nel_log=("mi fermo", "errore numero", "CODA VUOTA", "coda:"))
caso("rete assente, poi coda vuota", [RETE_KO, VUOTA], 0, chiamate_attese=3, attese_nel_log=("rete assente o connessione caduta", "CODA VUOTA"))
caso("vuota, poi rete assente, poi vuota due volte", [VUOTA, RETE_KO, VUOTA], 0, chiamate_attese=4, attese_nel_log=("CODA VUOTA",))
caso("accesso rifiutato cinque volte", [RIFIUTO], 5, chiamate_attese=5, attese_nel_log=("errore numero 5", "mi fermo"),
     vietate_nel_log=("CODA VUOTA", "coda:"))
caso("rifiuti alternati alla rete assente (il conto non si azzera)", [RIFIUTO, RETE_KO] * 4 + [RIFIUTO], 5, giri=12, chiamate_attese=9,
     attese_nel_log=("errore numero 5", "mi fermo"), vietate_nel_log=("CODA VUOTA", "coda:"))
caso("rifiuto seguito da una connessione caduta (conta come rifiuto)",
     [("", "Permission denied (publickey).\nclient_loop: send disconnect: Broken pipe\n", 255)], 5, chiamate_attese=5,
     attese_nel_log=("errore numero 5", "mi fermo"), vietate_nel_log=("rete assente", "CODA VUOTA", "coda:"))
caso("connessione azzerata dal nodo allo scambio delle chiavi (conta come rifiuto)",
     [("", "kex_exchange_identification: read: Connection reset by peer\n", 255)], 5, chiamate_attese=5,
     attese_nel_log=("errore numero 5", "mi fermo"), vietate_nel_log=("rete assente", "CODA VUOTA", "coda:"))
caso("nome del job con la barra verticale", [("7|CONTRAST-A|B|RUNNING\n" + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 1 job che fermano uno scambio; 7 CONTRAST-A|B (RUNNING)",), vietate_nel_log=("CODA VUOTA",))
caso("riga con due soli campi (stato mancante: vale RUNNING)", [("8|senza_stato\n" + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 1 job che fermano uno scambio; altri: 1",), vietate_nel_log=("CODA VUOTA",))
caso("job array in attesa", [("9_[1-3]|CONTRAST-ARR|PENDING\n" + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 1 job che fermano uno scambio; 9_[1-3] CONTRAST-ARR (PENDING)",), vietate_nel_log=("CODA VUOTA",))
caso("job di questa campagna in coda", [("10|STORAGE-RESTORE-SWAP-20261210-g1-a1|RUNNING\n" + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 1 job che fermano uno scambio; 10 STORAGE-RESTORE-SWAP-20261210-g1-a1 (RUNNING)",), vietate_nel_log=("CODA VUOTA",))
caso("riga di chiusura ripetuta", [(FINE + "\n" + FINE + "\n", "", 0)], 5, attese_nel_log=("lettura incompleta",),
     vietate_nel_log=("CODA VUOTA", "coda: 0"))
caso("stato con uno spazio in coda (non e' COMPLETING: il job conta, come nel cancello)", [("1|x|COMPLETING \n" + FINE + "\n", "", 0)], 10,
     attese_nel_log=("coda: 1 job che fermano uno scambio; altri: 1",), vietate_nel_log=("CODA VUOTA", "in chiusura"))
caso("riga di chiusura con uno spazio in coda (lettura non valida)", [(FINE + " \n", "", 0)], 5, attese_nel_log=("lettura incompleta",),
     vietate_nel_log=("CODA VUOTA", "coda: 0"))
caso("rete giu' al risveglio (non conta fra gli errori)", [("", "ssh: connect to host nodo.esempio port 22: Network is down\n", 255)], 10,
     chiamate_attese=6, attese_nel_log=("rete assente o connessione caduta",), vietate_nel_log=("mi fermo", "errore numero", "CODA VUOTA", "coda:"))
# Un agente finto non si usa con l'ssh vero: senza --ssh lo strumento rifiuta e non scrive nulla (nessun contatto con Leonardo).
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "agente.txt").write_text("", encoding="utf-8")
    r = subprocess.run([sys.executable, "-u", str(STRUMENTO), str(d / "log.txt"), "--certificati-da", str(d / "agente.txt"), "--giri", "1"],
                       capture_output=True, text=True)
    bene = r.returncode == 2 and not (d / "log.txt").exists() and "uso non valido" in r.stdout
    print(("ok      " if bene else "FALLITO ") + f"agente finto senza ssh finto: codice {r.returncode} (atteso 2), nessun file scritto")
    ok_tot += 1 if bene else 0
    male_tot += 0 if bene else 1
print(f"prova dell'attesa della coda vuota: {ok_tot} casi come attesi, {male_tot} no")
sys.exit(1 if male_tot else 0)
