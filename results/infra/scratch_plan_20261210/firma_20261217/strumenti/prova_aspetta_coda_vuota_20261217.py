#!/usr/bin/env python3
"""Prova di `aspetta_coda_vuota_20261217.py` con un ssh FINTO e avvisi CINECA FINTI: nessun contatto con Leonardo, nessuna
richiesta al sito CINECA, nessun job. I casi con certificato leggono i certificati dell'agente vero in un file temporaneo (mai
stampati): serve un certificato valido nell'agente. I casi senza certificato usano un file vuoto.

Uso: python3 prova_aspetta_coda_vuota_20261217.py     (crea e toglie le cartelle temporanee)
Parte 1: tutti i casi della prova del 14/12 (`prova_aspetta_coda_vuota.py`), rifatti sulla versione nuova con gli avvisi
invariati: il comportamento di prima non cambia.
Parte 2: i casi nuovi. Sessione chiusa dal nodo con avvisi invariati (non conta, una sola riga), anche con le righe «**»;
con avvisi non letti, con un rifiuto, allo scambio delle chiavi, su un'altra porta o con un codice diverso da 255 conta
(codice 5); avviso nuovo, avviso della sospensione modificato o sparito (codice 7, gli avvisi si leggono prima di ssh e anche
senza certificato); data in un formato non previsto (non lette); gli avvisi veri letti il 17/12 alle 17:37 (invariati);
uscita alla prima lettura riuscita con --esci-alla-riapertura (codice 8, anche con la coda vuota); senza l'opzione la coda
vuota esce ancora con 0; chiusura alternata alla rete assente (nessun errore); usi non validi (codice 2, nessun file).
Aggiunti dopo la rilettura: voce modificata dopo l'ultima modifica vista (7); sospensione con una data di modifica
diversa ma non successiva all'ultima vista (7); avviso nuovo con --esci-alla-riapertura (7
prima di 8, nessuna chiamata a ssh); voci che non sono dizionari, indirizzo nullo, JSON «null», un dizionario al posto
dell'elenco, JSON annidato troppo in profondita' (non lette, nessuna eccezione); titolo nullo (resta invariata); sessione
chiusa oltre il tetto di ore (9); senza certificato il tetto non scatta; --ultima-modifica e --avviso-dopo-ore non validi.
Non provato qui: curl che non risponde entro 60 secondi.
"""
import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path

QUI = Path(__file__).resolve().parent
STRUMENTO = QUI / "aspetta_coda_vuota_20261217.py"
VERI = QUI / "cineca_ultimi_post_20261217_1737.json"
FINE = "@@FINE_CODA"
SOSP = ("https://www.hpc.cineca.it/newsletter/temporary-suspension-of-login-nodes-access-to-leonardo-and-pitagora-"
        "due-to-security-vulnerability/")
ok_tot = male_tot = 0


def avvisi(*extra, sosp_mod="2026-12-16T19:19:30", con_sosp=True, efgw_mod="2026-12-16T19:23:46"):
    voci = list(extra)
    voci.append({"date_gmt": "2026-12-16T19:23:45", "modified_gmt": efgw_mod,
                 "title": {"rendered": "EFGW: Temporary suspension"}, "link": "https://www.hpc.cineca.it/newsletter/efgw/"})
    if con_sosp:
        voci.append({"date_gmt": "2026-12-16T19:18:41", "modified_gmt": sosp_mod,
                     "title": {"rendered": "Leonardo &amp; Pitagora: Temporary suspension"}, "link": SOSP})
    voci.append({"date_gmt": "2026-12-15T10:59:27", "modified_gmt": "2026-12-15T11:00:10",
                 "title": {"rendered": "Leonardo: emergency partial stop"}, "link": "https://www.hpc.cineca.it/newsletter/stop/"})
    return json.dumps(voci)


INV = avvisi()
NUOVO = avvisi({"date_gmt": "2026-12-17T18:00:00", "modified_gmt": "2026-12-17T18:00:00",
                "title": {"rendered": "Leonardo: login nodes access restored"}, "link": "https://www.hpc.cineca.it/newsletter/riapertura/"})
MODIFICATO = avvisi(sosp_mod="2026-12-17T16:00:00")
SENZA_SOSP = avvisi(con_sosp=False)
DATA_STRANA = json.dumps([{"date_gmt": "16/12/2026 19:18", "modified_gmt": "2026-12-16T19:19:30", "title": {"rendered": "x"}, "link": SOSP}])


def finto(d, nome, uscite):
    """Script che a ogni chiamata rende la voce successiva di `uscite` (l'ultima si ripete); conta le chiamate."""
    for i, (out, err, rc) in enumerate(uscite):
        (d / f"{nome}_out{i}").write_text(out, encoding="utf-8")
        (d / f"{nome}_err{i}").write_text(err, encoding="utf-8")
        (d / f"{nome}_rc{i}").write_text(str(rc), encoding="utf-8")
    s = d / f"{nome}.sh"
    s.write_text(
        "#!/bin/bash\n"
        f"d={d}\n"
        f'n=$(cat "$d/{nome}_n" 2>/dev/null || echo 0)\n'
        f'echo $((n + 1)) > "$d/{nome}_n"\n'
        f"u={len(uscite) - 1}\n"
        'if [ "$n" -gt "$u" ]; then n=$u; fi\n'
        f'printf "%s\\n" "$*" >> "$d/{nome}_comandi"\n'
        f'cat "$d/{nome}_out$n"; cat "$d/{nome}_err$n" >&2; exit "$(cat "$d/{nome}_rc$n")"\n', encoding="utf-8")
    return s


def conta(d, nome):
    f = d / f"{nome}_n"
    return int(f.read_text()) if f.is_file() else 0


def caso(nome, uscite, atteso, attese_nel_log=(), vietate_nel_log=(), cert=True, giri=6, chiamate_attese=None,
         notizie=(INV,), extra=(), conteggi=None, notizie_attese=None):
    """uscite: lista di (stdout, stderr, codice) del finto ssh; notizie: lista di stdout del finto curl (l'ultima si ripete)."""
    global ok_tot, male_tot
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ssh = finto(d, "ssh", uscite)
        cur = finto(d, "notizie", [(x, "", 0) if isinstance(x, str) else x for x in notizie])
        agente = d / "agente.txt"
        if cert:
            vero = subprocess.run(["ssh-add", "-L"], capture_output=True, text=True).stdout
            agente.write_text(vero, encoding="utf-8")
        else:
            agente.write_text("", encoding="utf-8")
        log = d / "log.txt"
        r = subprocess.run([sys.executable, "-u", str(STRUMENTO), str(log), "--ogni", "0.001", "--pausa-conferma", "0.05",
                            "--ssh", f"bash {ssh}", "--notizie", f"bash {cur}", "--certificati-da", str(agente), "--giri", str(giri),
                            "--scadenza", (datetime.datetime.now() + datetime.timedelta(hours=1)).isoformat(timespec="seconds"), *extra],
                           capture_output=True, text=True)
        testo = log.read_text(encoding="utf-8") if log.is_file() else ""
        chiamate = conta(d, "ssh")
        letture_avvisi = conta(d, "notizie")
        comandi = (d / "ssh_comandi").read_text(encoding="utf-8") if (d / "ssh_comandi").is_file() else ""
        bene = r.returncode == atteso and all(x in testo for x in attese_nel_log) and not any(x in testo for x in vietate_nel_log)
        bene = bene and all(testo.count(x) == n for x, n in (conteggi or {}).items())
        if chiamate_attese is not None:
            bene = bene and chiamate == chiamate_attese
        if notizie_attese is not None:
            bene = bene and letture_avvisi == notizie_attese
        bene = bene and all(riga.startswith("squeue -a -h -u ") and riga.endswith("&& echo " + FINE) for riga in comandi.splitlines())
        bene = bene and "Traceback" not in r.stdout + r.stderr
        print(("ok      " if bene else "FALLITO ") + f"{nome}: codice {r.returncode} (atteso {atteso}), chiamate al finto ssh {chiamate}, "
              f"letture degli avvisi {letture_avvisi}")
        if not bene:
            print(testo, r.stderr[-2000:])
        if bene:
            ok_tot += 1
        else:
            male_tot += 1


# ---------------- Parte 1: i casi del 14/12, con gli avvisi invariati ----------------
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

# ---------------- Parte 2: i casi nuovi del 17/12 ----------------
CHIUSA = ("", "Connection closed by 131.175.44.2 port 22\n", 255)
CHIUSA_PQ = ("", "** WARNING: connection is not using a post-quantum key exchange algorithm.\n** This session may be vulnerable "
                 "to \"store now, decrypt later\" attacks.\nConnection closed by 131.175.44.1 port 22\n", 255)
MSG_CHIUSO = "accesso al login ancora chiuso"
caso("sessione chiusa dal nodo, avvisi invariati, otto giri (non conta, una sola riga)", [CHIUSA], 10, giri=8, chiamate_attese=8,
     notizie_attese=8, attese_nel_log=(MSG_CHIUSO, "avvisi CINECA invariati"), conteggi={MSG_CHIUSO: 1, "avvisi CINECA invariati": 1},
     vietate_nel_log=("errore numero", "mi fermo", "coda:", "CODA VUOTA"))
caso("sessione chiusa con le righe ** davanti (non conta)", [CHIUSA_PQ], 10, chiamate_attese=6, attese_nel_log=(MSG_CHIUSO,),
     vietate_nel_log=("errore numero", "mi fermo"))
caso("sessione chiusa da indirizzi diversi (una sola riga)", [CHIUSA, ("", "Connection closed by 131.175.44.7 port 22\n", 255)], 10,
     giri=5, chiamate_attese=5, conteggi={MSG_CHIUSO: 1}, vietate_nel_log=("errore numero",))
caso("sessione chiusa ma avvisi non letti (conta: codice 5)", [CHIUSA], 5, notizie=("<html>non json</html>",), chiamate_attese=5,
     attese_nel_log=("avvisi CINECA NON LETTI", "errore numero 5", "mi fermo"), vietate_nel_log=(MSG_CHIUSO,))
caso("sessione chiusa, curl che fallisce (conta: codice 5)", [CHIUSA], 5, notizie=(("", "curl: (6) Could not resolve host", 6),),
     chiamate_attese=5, attese_nel_log=("avvisi CINECA NON LETTI: codice 6", "errore numero 5"), vietate_nel_log=(MSG_CHIUSO,))
caso("sessione chiusa, avvisi invariati, poi non letti, poi invariati (conta solo il giro non letto)", [CHIUSA], 10, giri=6,
     notizie=(INV, "rotto", INV), chiamate_attese=6, attese_nel_log=("errore numero 1",), vietate_nel_log=("errore numero 2", "mi fermo"))
caso("chiusa e rifiutata insieme (conta)", [("", "Permission denied (publickey).\nConnection closed by 131.175.44.1 port 22\n", 255)], 5,
     chiamate_attese=5, attese_nel_log=("errore numero 5",), vietate_nel_log=(MSG_CHIUSO,))
caso("chiusura allo scambio delle chiavi (conta)",
     [("", "kex_exchange_identification: Connection closed by remote host\nConnection closed by 131.175.44.1 port 22\n", 255)], 5,
     chiamate_attese=5, attese_nel_log=("errore numero 5",), vietate_nel_log=(MSG_CHIUSO,))
caso("chiusa su un'altra porta (conta)", [("", "Connection closed by 131.175.44.1 port 2222\n", 255)], 5, chiamate_attese=5,
     vietate_nel_log=(MSG_CHIUSO,))
caso("chiusa con un codice diverso da 255 (conta)", [("", "Connection closed by 131.175.44.1 port 22\n", 1)], 5, chiamate_attese=5,
     vietate_nel_log=(MSG_CHIUSO,))
caso("avviso nuovo al terzo giro (codice 7, prima di ssh)", [CHIUSA], 7, notizie=(INV, INV, NUOVO), chiamate_attese=2, notizie_attese=3,
     attese_nel_log=("AVVISO CINECA NUOVO O MODIFICATO", "login nodes access restored", "2026-12-17T18:00:00"))
caso("avviso della sospensione modificato (codice 7, nessuna chiamata a ssh)", [CHIUSA], 7, notizie=(MODIFICATO,), chiamate_attese=0,
     attese_nel_log=("AVVISO CINECA NUOVO O MODIFICATO", "voce modificata il 2026-12-17T16:00:00 UTC: Leonardo &amp; Pitagora"))
caso("sospensione con una data di modifica diversa ma non successiva all'ultima vista (codice 7)", [CHIUSA], 7,
     notizie=(avvisi(sosp_mod="2026-12-16T19:00:00"),), chiamate_attese=0,
     attese_nel_log=("stato modificato (ultima modifica 2026-12-16T19:00:00 UTC)",))
caso("avviso della sospensione sparito (codice 7)", [CHIUSA], 7, notizie=(SENZA_SOSP,), chiamate_attese=0,
     attese_nel_log=("non e' piu' fra gli ultimi sei",))
caso("senza certificato, avviso nuovo (codice 7, nessuna chiamata a ssh)", [CHIUSA], 7, cert=False, notizie=(INV, NUOVO),
     chiamate_attese=0, attese_nel_log=("nessun certificato ssh valido", "AVVISO CINECA NUOVO O MODIFICATO"))
caso("senza certificato, avvisi invariati", [CHIUSA], 10, cert=False, giri=3, chiamate_attese=0, notizie_attese=3,
     attese_nel_log=("nessun certificato ssh valido", "avvisi CINECA invariati"), vietate_nel_log=(MSG_CHIUSO, "errore numero"))
caso("data in un formato non previsto (non lette; la chiusura conta)", [CHIUSA], 5, notizie=(DATA_STRANA,), chiamate_attese=5,
     attese_nel_log=("avvisi CINECA NON LETTI", "errore numero 5"))
if VERI.is_file():
    caso("gli avvisi veri letti il 17/12 alle 17:37 (invariati)", [CHIUSA], 10, giri=3, notizie=(VERI.read_text(encoding="utf-8"),),
         chiamate_attese=3, attese_nel_log=("avvisi CINECA invariati", MSG_CHIUSO), vietate_nel_log=("errore numero",))
else:
    print("FALLITO manca il file degli avvisi veri:", VERI)
    male_tot += 1
caso("riapertura: chiusa, chiusa, poi una lettura riuscita (codice 8)", [CHIUSA, CHIUSA, (L3 + FINE + "\n", "", 0)], 8,
     extra=("--esci-alla-riapertura",), chiamate_attese=3, attese_nel_log=(MSG_CHIUSO, "coda: 1 job", "LOGIN RIAPERTO"))
caso("riapertura con la coda vuota (codice 8, non 0)", [VUOTA], 8, extra=("--esci-alla-riapertura",), chiamate_attese=1,
     attese_nel_log=("LOGIN RIAPERTO", "coda: 0 job"), vietate_nel_log=("CODA VUOTA",))
caso("senza --esci-alla-riapertura: chiusa, poi coda vuota due volte (codice 0)", [CHIUSA, VUOTA], 0, chiamate_attese=3,
     attese_nel_log=(MSG_CHIUSO, "CODA VUOTA"), vietate_nel_log=("LOGIN RIAPERTO",))
caso("chiusa, rete assente, chiusa (nessun errore)", [CHIUSA, RETE_KO, CHIUSA], 10, giri=6, chiamate_attese=6,
     attese_nel_log=(MSG_CHIUSO, "rete assente"), vietate_nel_log=("errore numero",))
caso("errore vero fra due chiusure (la chiusura dopo si riscrive)", [CHIUSA, RIFIUTO, CHIUSA], 10, giri=4, chiamate_attese=4,
     attese_nel_log=("errore numero 1",), vietate_nel_log=("errore numero 2",), conteggi={MSG_CHIUSO: 2})
caso("rifiuto dopo quattro chiusure (il conto parte da zero: le chiusure non contano)", [CHIUSA] * 4 + [RIFIUTO], 10, giri=6,
     chiamate_attese=6, attese_nel_log=("errore numero 2",), vietate_nel_log=("errore numero 3",))

# ---------------- Casi aggiunti dopo la rilettura del 17/12 pomeriggio ----------------
caso("voce modificata dopo l'ultima modifica vista (EFGW, codice 7, nessuna chiamata a ssh)", [CHIUSA], 7,
     notizie=(avvisi(efgw_mod="2026-12-17T10:00:00"),), chiamate_attese=0, attese_nel_log=("voce modificata il 2026-12-17T10:00:00",))
caso("avviso nuovo con --esci-alla-riapertura (7 prima di 8, nessuna chiamata a ssh)", [(L3 + FINE + "\n", "", 0)], 7,
     extra=("--esci-alla-riapertura",), notizie=(NUOVO,), chiamate_attese=0, attese_nel_log=("AVVISO CINECA NUOVO O MODIFICATO",),
     vietate_nel_log=("LOGIN RIAPERTO",))
caso("voci che non sono dizionari (non lette; la chiusura conta)", [CHIUSA], 5, notizie=(json.dumps([1, 2]),), chiamate_attese=5,
     attese_nel_log=("avvisi CINECA NON LETTI: voce non prevista", "errore numero 5"))
caso("indirizzo nullo (non lette; la chiusura conta)", [CHIUSA], 5,
     notizie=(json.dumps([{"date_gmt": "2026-12-16T19:18:41", "modified_gmt": "2026-12-16T19:19:30", "title": {"rendered": "x"},
                           "link": None}]),), chiamate_attese=5, attese_nel_log=("avvisi CINECA NON LETTI", "errore numero 5"))
caso("titolo nullo (resta invariata)", [CHIUSA], 10, giri=3, chiamate_attese=3,
     notizie=(json.dumps([dict(v, title=None) for v in json.loads(INV)]),), attese_nel_log=("avvisi CINECA invariati", MSG_CHIUSO),
     vietate_nel_log=("errore numero",))
caso("JSON «null» (non lette)", [CHIUSA], 5, notizie=("null",), chiamate_attese=5,
     attese_nel_log=("avvisi CINECA NON LETTI: elenco vuoto o non previsto", "errore numero 5"))
caso("un dizionario al posto dell'elenco (non lette)", [CHIUSA], 5, notizie=('{"code": "rest_no_route"}',), chiamate_attese=5,
     attese_nel_log=("avvisi CINECA NON LETTI", "errore numero 5"))
caso("JSON annidato troppo in profondita' (non lette, nessuna eccezione)", [CHIUSA], 5, notizie=("[" * 200000 + "]" * 200000,),
     chiamate_attese=5, attese_nel_log=("avvisi CINECA NON LETTI: risposta non JSON", "errore numero 5"))
caso("sessione chiusa oltre il tetto di ore (codice 9)", [CHIUSA], 9, giri=2000, extra=("--avviso-dopo-ore", "0.0001"),
     attese_nel_log=(MSG_CHIUSO, "da ricontrollare", "esce con 9 dopo 0.0001 ore di fila"), vietate_nel_log=("errore numero", "mi fermo"))
caso("senza certificato il tetto non scatta (nessun tentativo, nessuna chiusura)", [CHIUSA], 10, cert=False, giri=5,
     extra=("--avviso-dopo-ore", "0.0001"), chiamate_attese=0, vietate_nel_log=(MSG_CHIUSO, "da ricontrollare"))

# ---------------- Usi non validi: nessun contatto, nessun file ----------------
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "agente.txt").write_text("", encoding="utf-8")
    prove = [
        ("agente finto senza ssh finto", ["--certificati-da", str(d / "agente.txt"), "--giri", "1"]),
        ("avvisi finti senza ssh finto", ["--notizie", "echo []", "--giri", "1"]),
        ("data di riferimento non valida", ["--ssh", "true", "--notizie", "echo []", "--ultimo-avviso", "ieri", "--giri", "1"]),
        ("ultima modifica non valida", ["--ssh", "true", "--notizie", "echo []", "--ultima-modifica", "2026-12-16", "--giri", "1"]),
        ("tetto di ore non positivo", ["--ssh", "true", "--notizie", "echo []", "--avviso-dopo-ore", "0", "--giri", "1"]),
    ]
    for nome, args in prove:
        log = d / f"log_{abs(hash(nome))}.txt"
        r = subprocess.run([sys.executable, "-u", str(STRUMENTO), str(log), *args], capture_output=True, text=True)
        bene = r.returncode == 2 and not log.exists() and "uso non valido" in r.stdout
        print(("ok      " if bene else "FALLITO ") + f"{nome}: codice {r.returncode} (atteso 2), nessun file scritto")
        ok_tot += 1 if bene else 0
        male_tot += 0 if bene else 1
print(f"prova dell'attesa della coda vuota (versione del 17/12): {ok_tot} casi come attesi, {male_tot} no")
sys.exit(1 if male_tot else 0)
