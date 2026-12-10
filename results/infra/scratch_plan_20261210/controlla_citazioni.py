#!/usr/bin/env python3
"""Ricontrolla parola per parola le citazioni di `citazioni_cineca.json` sulle pagine CINECA salvate in locale.

Le pagine non stanno nel repo (sono di CINECA): si scaricano con il browser o con curl nella cartella passata come
secondo argomento, con i nomi indicati in PAGINE. Il controllo toglie i tag, decodifica le entità e riduce gli spazi;
una citazione è «TROVATA» solo se compare identica nel testo così ottenuto (virgolette e apostrofi tipografici
valgono come quelli semplici). Le voci `meta` si cercano nell'HTML grezzo
(servono per data e ora di pubblicazione degli avvisi).

Uso:  python3 controlla_citazioni.py citazioni_cineca.json <cartella delle pagine> > citazioni_cineca_esito_20261210.txt
"""
import html
import json
import re
import sys
from pathlib import Path

PAGINE = {
    "https://docs.hpc.cineca.it/hpc/hpc_data_storage.html": "data_storage.html",
    "https://www.hpc.cineca.it/newsletter/leonardo-g100-access-suspended-due-to-a-security-vulnerability/": "avviso_0912.html",
    "https://www.hpc.cineca.it/newsletter/temporary-suspension-of-access-to-leonardo-g100-pitagora-efgw-login-nodes/": "avviso_temp.html",
    "https://www.hpc.cineca.it/newsletter/leonardo-g100-pitagora-efgw-back-in-production/": "avviso_back.html",
    "https://www.hpc.cineca.it/hpc-access/access-cineca-resources/iscra-projects/iscra-users-guidelines/": "iscra_guidelines.html",
    "https://www.hpc.cineca.it/hpc-access/access-cineca-resources/iscra-projects/iscra-project-size/": "iscra_size.html",
    "https://www.hpc.cineca.it/user-support/help-desk/": "helpdesk.html",
    "https://docs.hpc.cineca.it/hpc/leonardo.html": "leonardo.html",
    "https://docs.hpc.cineca.it/general/access.html": "access.html",
    "https://www.hpc.cineca.it/newsletter/leonardo-scratch-usage-critical-temporary-user-quota-introduced/": "avviso_scratch_1011.html",
    "https://www.hpc.cineca.it/newsletter/leonardo-scratch-quota-removed/": "avviso_scratch_1211.html",
    "https://www.hpc.cineca.it/newsletter/leonardo-accounting-procedure-issues-from-december-5th/": "avviso_saldo_0912.html",
}


def testo(raw: str) -> str:
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw)
    return semplici(re.sub(r"\s+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))))


def semplici(s: str) -> str:
    """Virgolette e apostrofi tipografici equiparati a quelli semplici (le pagine usano i primi, i documenti i secondi)."""
    return s.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))


def main() -> int:
    voci = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cartella = Path(sys.argv[2])
    trovate = mancanti = 0
    for voce in voci:
        url = voce["url"]
        raw = (cartella / PAGINE[url]).read_text(encoding="utf-8", errors="replace")
        pulito = testo(raw)
        for citazione in voce.get("quotes", []):
            ok = semplici(re.sub(r"\s+", " ", citazione)) in pulito
            trovate += ok
            mancanti += not ok
            print(f"{'TROVATA' if ok else 'NON TROVATA'} | {url} | {citazione}")
        for meta in voce.get("meta", []):
            ok = meta in raw
            trovate += ok
            mancanti += not ok
            print(f"{'TROVATA' if ok else 'NON TROVATA'} | {url} | (HTML grezzo) {meta}")
    print(f"citazioni trovate: {trovate}; non trovate: {mancanti}")
    return 0 if mancanti == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
