#!/usr/bin/env python3
"""Estratto pubblicabile della diagnostica di un tentativo ssh (`ssh -v`): solo righe di un elenco fisso, con principale e
impronte dei certificati, nome utente e percorsi locali omessi. Il nome utente su Leonardo si legge da un file locale fuori
dal repo (~/wearusfm_local/utente_leonardo.txt), mai scritto qui. Alla fine un controllo ferma tutto (codice 1, nessuna
uscita) se nell'estratto resta un indirizzo di posta, un'impronta o il nome utente.
Uso: estrai_diagnosi_ssh_20261217.py <stderr> <stdout> <codice>"""
import re
import sys
from pathlib import Path

err = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines()
out = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace").splitlines()
codice = sys.argv[3]
f_utente = Path.home() / "wearusfm_local" / "utente_leonardo.txt"
utente = f_utente.read_text(encoding="utf-8").strip() if f_utente.is_file() else ""
SCELTE = ("debug1: OpenSSH_", "debug1: Connecting to ", "debug1: Connection established.", "debug1: Remote protocol version",
          "debug1: Host 'login.leonardo.cineca.it' is known and matches", "debug1: Authentications that can continue:",
          "debug1: Offering public key:", "debug1: Server accepts key:", "Connection closed by ", "Authenticated to",
          "Permission denied")


def pulisci(r):
    r = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<principale del certificato>", r)
    r = re.sub(r"SHA256:[A-Za-z0-9+/=]+", "SHA256:<impronta omessa>", r)
    r = re.sub(r"/Users/\S+", "<file locale>", r)
    if utente:
        r = re.sub(r"\b" + re.escape(utente) + r"\b", "<utente>", r)
    return r


scelte = [pulisci(r) for r in err if r.startswith(SCELTE)]
testo = [
    "# Estratto della diagnostica di UN solo tentativo ssh in sola lettura dal Mac, 17/12/2026 alle 17:37: stesse opzioni del",
    "# wrapper sshl.sh (BatchMode, ProxyCommand=none, ControlMaster=no, StrictHostKeyChecking=yes, ConnectTimeout=30) piu' -v;",
    "# comando remoto previsto, di sola lettura: date; hostname; head -n 60 /etc/motd. Nessun rinnovo del certificato.",
    f"# Righe scelte da un elenco fisso: {len(scelte)} su {len(err)} di stderr; principale e impronte dei certificati, nome utente",
    "# e percorsi locali omessi.",
    f"# Codice d'uscita di ssh: {codice}. Uscita standard: {len(out)} righe (il comando remoto non e' stato eseguito).",
    f"# Righe «Authenticated to»: {sum('Authenticated to' in r for r in err)}.",
    *scelte,
]
resta = [r for r in scelte if "@" in r or re.search(r"SHA256:(?!<)", r) or (utente and re.search(r"\b" + re.escape(utente) + r"\b", r))]
if resta or not utente:
    print("estratto NON scritto: " + ("manca il file del nome utente" if not utente else f"{len(resta)} righe con dati da omettere"),
          file=sys.stderr)
    sys.exit(1)
print("\n".join(testo))
