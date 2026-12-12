#!/usr/bin/env python3
"""Prova di `aspetta_esito_job.py` senza Leonardo: certificati FINTI firmati qui (chiavi di prova create e buttate in una
cartella temporanea) e comandi ssh FINTI che stampano righe di `sacct` preparate.

Punto principale: con un certificato scaduto, non ancora valido, in scadenza entro il margine, senza scadenza leggibile, o
senza certificato, il comando ssh NON deve essere chiamato nemmeno una volta; quando nell'agente compare un certificato
valido le letture riprendono da sole; se il certificato scade mentre l'attesa gira le chiamate si fermano.
Di ogni caso si controlla anche che a video, negli errori e nel file di uscita non compaia materiale del certificato
(chiave, impronta, identita', principal, seriale).
NON provati qui: il percorso vero (`ssh-add -L` sull'agente e il wrapper `sshl.sh`: li prova l'avvio vero) e una risposta
che non arriva entro 120 secondi.
Uso, da qualunque cartella: python3 prova_aspetta_esito.py
"""
import datetime
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

QUI = Path(__file__).resolve().parent
ATTESA = QUI / "aspetta_esito_job.py"
JOB = "66835079"
NOME = "STORAGE-RESTORE-COPY-20261210-a1"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fmt(t):
    return t.strftime("%Y%m%d%H%M%S")


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    assert run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / "ca")]).returncode == 0
    assert run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / "u")]).returncode == 0
    ora = datetime.datetime.now()
    h = datetime.timedelta(hours=1)
    sec = datetime.timedelta(seconds=1)

    def cert(nome, da=None, a=None, validita=None):
        opz = ["-V", validita] if validita else (["-V", f"{fmt(da)}:{fmt(a)}"] if da is not None else [])
        r = run(["ssh-keygen", "-q", "-s", str(d / "ca"), "-I", "prova", "-n", "prova", "-z", "424242", *opz, str(d / "u.pub")])
        assert r.returncode == 0, r.stderr
        shutil.move(str(d / "u-cert.pub"), str(d / f"{nome}.pub"))
        return (d / f"{nome}.pub").read_text().strip()

    scaduto = cert("scaduto", ora - 2 * h, ora - h)
    futuro = cert("futuro", ora + h, ora + 2 * h)
    valido = cert("valido", ora - h / 12, ora + 2 * h)
    quasi = cert("quasi", ora - h / 12, ora + 45 * sec)        # valido adesso, ma scade entro il margine di 90 s
    margine = cert("margine", ora - h / 12, ora + 80 * sec)    # come sopra, piu' vicino al margine
    oltre = cert("oltre", ora - h / 12, ora + 300 * sec)       # valido e oltre il margine
    eterno = cert("eterno")                                    # «Valid: forever»: non e' una prova di validita' a tempo
    # validi adesso, ma con una riga «Valid» senza inizio o senza fine: lo strumento non li accetta come prova e aspetta
    # (il certificato di CINECA ha sempre inizio e fine)
    solo_inizio = cert("solo_inizio", validita=f"{fmt(ora - h)}:forever")   # «Valid: after …»
    solo_fine = cert("solo_fine", validita=f"always:{fmt(ora + 2 * h)}")    # «Valid: before …»
    chiave = (d / "u.pub").read_text().strip()
    # materiale che non deve uscire mai: i blocchi base64 di chiavi e certificati e l'impronta della chiave di prova
    SEGRETI = {x.split()[1] for x in (scaduto, futuro, valido, quasi, margine, oltre, eterno, solo_inizio, solo_fine, chiave)}
    impronta = run(["ssh-keygen", "-l", "-f", str(d / "u.pub")]).stdout.split()
    SEGRETI |= {impronta[1]} if len(impronta) > 1 else set()

    def agente(nome, righe):
        p = d / f"agente_{nome}.txt"
        p.write_text("\n".join(righe) + ("\n" if righe else ""))
        return p

    def finto(nome, corpo):
        """Comando ssh finto: annota la chiamata in un file, poi esegue il corpo (@SEGNO@, @AGENTE@, @DIR@ sostituiti)."""
        p = d / f"ssh_{nome}.sh"
        segno = d / f"chiamate_{nome}.txt"
        corpo = corpo.replace("@SEGNO@", str(segno)).replace("@AGENTE@", str(d / f"agente_{nome}.txt")).replace("@DIR@", str(d))
        p.write_text(f"#!/bin/bash\necho chiamata >> '{segno}'\n{corpo}\n")
        return p, segno

    # campi nell'ordine chiesto dallo strumento: JobID|State|Elapsed|ExitCode|Reason|JobName
    riga = lambda stato, cod="0:0", nome=NOME: f"echo '{JOB}|{stato}|00:20:00|{cod}|None|{nome}'"
    rifiuto = "echo 'Permission denied (publickey).' >&2; exit 255"
    # quattro errori, una lettura riuscita, altri quattro errori, poi il job finito: il conto degli errori deve ripartire
    altalena = ("n=$(($(wc -l < '@SEGNO@')))\ncase \"$n\" in\n  5) " + riga("PENDING") + " ;;\n  1|2|3|4|6|7|8|9) " + rifiuto + " ;;\n  *) "
                + riga("COMPLETED") + " ;;\nesac")
    # quattro errori; alla quarta chiamata il certificato dell'agente diventa quello scaduto e un secondo dopo torna valido;
    # poi altri quattro errori e il job finito. Mentre il certificato e' scaduto nessuna chiamata; il conto riparte.
    scade = ("n=$(($(wc -l < '@SEGNO@')))\nif [ \"$n\" -eq 4 ]; then\n  cp '@DIR@/scaduto.pub' '@AGENTE@.a' && mv '@AGENTE@.a' '@AGENTE@'\n"
             "  ( sleep 1; cp '@DIR@/valido.pub' '@AGENTE@.b' && mv '@AGENTE@.b' '@AGENTE@' ) >/dev/null 2>&1 &\nfi\n"
             "if [ \"$n\" -le 8 ]; then " + rifiuto + "; fi\n" + riga("COMPLETED"))
    passata = (ora - h).isoformat(timespec="seconds")
    casi = [
        # nome, righe dell'agente, corpo del finto ssh, altre opzioni, codice atteso, chiamate ssh attese, testo atteso
        ("scaduto", [scaduto], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("futuro", [futuro], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("in_scadenza", [quasi], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("entro_il_margine", [margine], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("senza_scadenza_leggibile", [eterno], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("agente_vuoto", [], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("solo_chiave", [chiave], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("oltre_il_margine", [oltre], riga("PENDING"), ["--giri", "1"], 10, 1, "PENDING"),
        ("in_coda", [valido], riga("PENDING"), ["--giri", "2"], 10, 2, "PENDING"),
        ("finito_bene", [valido], riga("COMPLETED"), [], 0, 1, "FINITO: job 66835079 in stato COMPLETED (codice 0:0)"),
        ("fallito", [valido], riga("FAILED", "1:0"), [], 0, 1, "FINITO: job 66835079 in stato FAILED (codice 1:0)"),
        ("cancellato", [valido], riga("CANCELLED by 12345"), [], 0, 1, "in stato CANCELLED"),
        ("nodo_perso", [valido], riga("NODE_FAIL", "0:0"), [], 0, 1, "in stato NODE_FAIL"),
        ("limite_di_tempo", [valido], riga("TIMEOUT", "0:0"), [], 0, 1, "in stato TIMEOUT"),
        ("in_chiusura", [valido], riga("COMPLETING"), ["--giri", "1"], 10, 1, "COMPLETING"),
        ("assente_una_volta", [valido], "true", ["--giri", "1"], 10, 1, "ASSENTE"),
        ("assente_a_lungo", [valido], "true", [], 6, 12, "12 letture di fila in cui sacct non conosce il job"),
        ("rifiutato", [valido], rifiuto, [], 5, 5, "5 errori ssh di fila"),
        ("rete", [valido], "echo 'ssh: connect to host esempio port 22: Operation timed out' >&2; exit 255", [], 5, 5, "5 errori ssh di fila"),
        ("chiave_host", [valido], "echo 'Host key verification failed.' >&2; exit 255", [], 4, 1, "PROBLEMA SULLA CHIAVE DELL'HOST"),
        ("due_certificati", [scaduto, chiave, valido], riga("RUNNING"), ["--giri", "1"], 10, 1, "RUNNING"),
        ("scadenza_passata", [valido], riga("PENDING"), ["--scadenza", passata], 3, 1, "SCADENZA raggiunta"),
        ("scadenza_passata_senza_certificato", [scaduto], riga("PENDING"), ["--scadenza", passata], 3, 0, "SCADENZA raggiunta"),
        ("job_non_numerico", [valido], riga("PENDING"), [], 2, 0, "uso non valido"),
        # aggiunti dopo la seconda rilettura del 12/12
        ("nome_con_barre", [valido], riga("COMPLETED", "0:0", "nome|con|barre"), [], 0, 1, "FINITO: job 66835079 in stato COMPLETED (codice 0:0)"),
        ("nome_con_barre_in_coda", [valido], riga("PENDING", "0:0", "COMPLETED|finto"), ["--giri", "1"], 10, 1, "PENDING"),
        ("stato_non_previsto", [valido], riga("LAUNCH_FAILED"), ["--giri", "1"], 10, 1, "stato non previsto «LAUNCH_FAILED»"),
        ("riaccodato", [valido], riga("REQUEUED"), ["--giri", "1"], 10, 1, "REQUEUED"),
        ("sospeso", [valido], riga("SUSPENDED"), ["--giri", "1"], 10, 1, "SUSPENDED"),
        ("scadenza_con_fuso", [valido], riga("PENDING"), ["--scadenza", "2026-12-14T09:00:00+01:00"], 2, 0, "senza fuso"),
        ("intervallo_non_valido", [valido], riga("PENDING"), ["--ogni", "nan"], 2, 0, "uso non valido"),
        ("job_cifre_non_ascii", [valido], riga("PENDING"), [], 2, 0, "uso non valido"),
        ("errori_poi_lettura", [valido], altalena, [], 0, 10, "FINITO: job 66835079 in stato COMPLETED"),
        ("scade_e_torna", [valido], scade, [], 0, 9, "FINITO: job 66835079 in stato COMPLETED"),
        ("ssh_mancante", [valido], "true", [], 5, 0, "5 errori ssh di fila"),
        ("certificato_senza_fine", [solo_inizio], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
        ("certificato_senza_inizio", [solo_fine], riga("COMPLETED"), ["--giri", "2"], 10, 0, "nessun certificato ssh valido"),
    ]
    JOB_DEL_CASO = {"job_non_numerico": "abc", "job_cifre_non_ascii": "６６８３"}
    male = 0

    def giudica(nome, r, atteso, fatte, chiamate, testo, out=None, in_piu=True):
        global male
        scritto = out.read_text() if out is not None and out.exists() else ""
        ok = r.returncode == atteso and fatte == chiamate and testo in (r.stdout + r.stderr) and in_piu
        # del certificato non deve uscire nulla oltre all'ora di fine: ne' a video, ne' negli errori, ne' nel file
        tutto = (r.stdout + r.stderr + scritto).replace("giri di prova", "")
        parole = ("ssh-ed25519", "cert-v01", "prova", "SHA256:", "Key ID", "Principals", "Serial", "424242")
        pulito = not any(x in tutto for x in parole) and not any(s in tutto for s in SEGRETI)
        ok = ok and pulito
        male += not ok
        print(f"{'ok      ' if ok else 'FALLITO '} {nome}: codice {r.returncode} (atteso {atteso}); chiamate ssh {fatte} (attese {chiamate}); "
              f"testo atteso presente: {testo in (r.stdout + r.stderr)}; uscite e file senza materiale del certificato: {pulito}")
        if not ok:
            print(r.stdout[-1200:], r.stderr[-600:])

    for nome, righe, corpo, opz, atteso, chiamate, testo in casi:
        ag = agente(nome, righe)
        ssh, segno = finto(nome, corpo)
        out = d / f"out_{nome}.txt"
        comando_ssh = str(d / "comando_che_non_esiste") if nome == "ssh_mancante" else f"bash {ssh}"
        r = run([sys.executable, "-u", str(ATTESA), JOB_DEL_CASO.get(nome, JOB), str(out), "--ogni", "0.002", "--ssh", comando_ssh, "--certificati-da", str(ag), *opz],
                timeout=180)
        fatte = len(segno.read_text().splitlines()) if segno.exists() else 0
        in_piu = True
        if nome == "scade_e_torna":   # in mezzo deve esserci il giro senza certificato, e poi la ripresa
            a_, b_, c_ = r.stdout.find("errore ssh numero 4"), r.stdout.find("nessun certificato ssh valido"), r.stdout.rfind("riprendo le letture")
            in_piu = 0 <= a_ < b_ < c_ and "errore ssh numero 5" not in r.stdout
        if nome == "errori_poi_lettura":
            in_piu = "errore ssh numero 5" not in r.stdout and r.stdout.count("errore ssh numero 4") == 2
        giudica(nome, r, atteso, fatte, chiamate, testo, out, in_piu)

    # ripresa dopo il rinnovo: l'agente ha un certificato scaduto, poi ne compare uno valido
    ag = agente("ripresa", [scaduto])
    ssh, segno = finto("ripresa", riga("COMPLETED"))
    out = d / "out_ripresa.txt"
    p = subprocess.Popen([sys.executable, "-u", str(ATTESA), JOB, str(out), "--ogni", "0.005", "--ssh", f"bash {ssh}", "--certificati-da", str(ag), "--giri", "400"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.time()   # si aspetta il messaggio, non un tempo fisso: un avvio lento non falsa la prova
    while time.time() - t0 < 60 and not (out.exists() and "nessun certificato ssh valido" in out.read_text()):
        time.sleep(0.05)
    visto = out.exists() and "nessun certificato ssh valido" in out.read_text()
    time.sleep(1.0)    # qualche giro con il certificato scaduto
    prima = len(segno.read_text().splitlines()) if segno.exists() else 0
    nuovo = d / "agente_ripresa.nuovo"
    nuovo.write_text(scaduto + "\n" + valido + "\n")
    os.replace(nuovo, ag)   # sostituzione in un colpo solo: il file non viene mai letto a meta'
    so, se = p.communicate(timeout=180)
    r = subprocess.CompletedProcess(p.args, p.returncode, so, se)
    fatte = len(segno.read_text().splitlines()) if segno.exists() else 0
    ordine = 0 <= so.find("nessun certificato ssh valido") < so.find("riprendo le letture") < so.find("FINITO: job")
    giudica("ripresa_dopo_il_rinnovo", r, 0, fatte, 1, "FINITO: job 66835079 in stato COMPLETED", out, visto and prima == 0 and ordine)

    # senza il wrapper accanto e senza --ssh: si ferma subito, non tenta nulla
    solo = d / "solo"
    solo.mkdir()
    shutil.copyfile(ATTESA, solo / "aspetta_esito_job.py")
    r = run([sys.executable, "-u", str(solo / "aspetta_esito_job.py"), JOB, str(d / "out_solo.txt"), "--giri", "1", "--certificati-da", str(agente("solo", [valido]))], timeout=60)
    giudica("wrapper_mancante", r, 2, 0, 0, "manca il wrapper")

    totale = len(casi) + 2
    senza = sum(1 for c in casi if c[5] == 0 and c[1] != [valido])
    print(f"prova dell'attesa: {totale - male} casi come attesi, {male} no (casi senza un certificato che lo strumento accetta, con 0 chiamate ssh attese: {senza})")
    sys.exit(1 if male else 0)
