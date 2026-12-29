#!/usr/bin/env python3
"""Cerca nel registro condiviso e in docs/decisioni.md le righe, nelle voci dal 27/12/2026 in poi, che nominano le decisioni
rimaste aperte nella proposta C1/C2 (sezione 6): richiesta a CINECA (decisione 4), grezzi (decisione 6), data mover
(decisione 7), array di Kaifosh. Serve a dire se dopo la firma del 27/12 c'e' una voce che le chiude. Stampa solo numeri di
riga e l'inizio della riga: che nessuna riga dica «inviata», «presa» o «firmata» va letto sulle righe stesse.

Nella prima coppia di file (questo ramo) le voci si riconoscono dal titolo («##» o «###») con la data scritta 2026-12-27
oppure 27/12/2026. Negli altri rami i titoli hanno forme diverse (data in mezzo al titolo, o voci scritte come paragrafi):
per ogni coppia in piu' (le copie degli stessi due file prese dalla punta di un altro ramo con «git show») lo strumento non
guarda le date. Cerca le parole in tutto il file e stampa le righe il cui testo non c'e' in nessuna riga dei due file di
questo ramo, con l'ultimo titolo che le precede: sono le righe che quel ramo ha in piu'. Nei titoli degli altri rami il nome
della chat che firma la voce, fra virgolette basse dopo «Claude», e' sostituito con «(altra chat)».

Uso: python3 -I ricerca_decisioni_aperte_20261229.py <registro> <decisioni.md> [<etichetta>=<registro>,<decisioni.md> ...]
"""
import re
import sys

CHIAVI = re.compile(r"decision[ei] 4\b|decision[ei] 6\b|decision[ei] 7\b|decisioni 4, 6|data mover|[Kk]aifosh|richiesta a CINECA")
DAL = "2026-12-27"


def data_del_titolo(riga):
    if not re.match(r"^#{2,3} ", riga):
        return None
    m = re.match(r"^#{2,3} (\d{4})-(\d{2})-(\d{2})\b", riga)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.match(r"^#{2,3} (\d{2})/(\d{2})/(\d{4})\b", riga)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    return ""  # titolo senza data: chiude la voce precedente


def cerca(percorso):
    """Restituisce (voci dal 27/12, righe trovate come (numero, titolo della voce, testo))."""
    try:
        righe = open(percorso, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return 0, []
    dentro, titolo, voci, trovate = False, None, 0, []
    for n, r in enumerate(righe, 1):
        d = data_del_titolo(r)
        if d is not None:
            dentro = bool(d) and d >= DAL
            titolo = (n, r.strip()[:120])
            if dentro:
                voci += 1
                if CHIAVI.search(r):
                    trovate.append((n, titolo, r.strip()))
            continue
        if dentro and CHIAVI.search(r):
            trovate.append((n, titolo, r.strip()))
    return voci, trovate


def cerca_ovunque(percorso, note):
    """Righe con le parole cercate, in tutto il file, il cui testo non e' fra le righe note; con l'ultimo titolo prima."""
    try:
        righe = open(percorso, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return 0, []
    titolo, tutte, nuove = (0, "(inizio del file)"), 0, []
    for n, r in enumerate(righe, 1):
        s = r.strip()
        if s.startswith("#") or re.match(r"^\*\*\d{2}/\d{2}/\d{4}", s):
            titolo = (n, s[:120])
        if CHIAVI.search(r):
            tutte += 1
            if s not in note:
                nuove.append((n, titolo, s))
    return tutte, nuove


def senza_chat(testo):
    return re.sub(r"Claude «[^»]*»", "Claude «(altra chat)»", testo)


def stampa(trovate):
    ultimo = None
    for n, titolo, testo in trovate:
        if titolo != ultimo:
            print(f"  voce alla riga {titolo[0]}: {senza_chat(titolo[1])}")
            ultimo = titolo
        print(f"    {n}: {senza_chat(testo)[:200]}")


def main():
    reg, dec = sys.argv[1], sys.argv[2]
    print(f"# voci dal {DAL} in poi: righe che nominano le decisioni rimaste aperte nella proposta C1/C2, sezione 6")
    note = set()
    for nome, percorso in (("registro condiviso", reg), ("docs/decisioni.md", dec)):
        voci, trovate = cerca(percorso)
        print(f"## {nome}, su questo ramo: voci dal {DAL} in poi {voci}; righe trovate {len(trovate)}")
        stampa(trovate)
        note |= {r.strip() for r in open(percorso, encoding="utf-8", errors="replace").read().splitlines()}
    if sys.argv[3:]:
        print("# altri rami: righe con le stesse parole, in tutto il file, il cui testo non c'e' in nessuna riga dei due file di questo ramo")
    for arg in sys.argv[3:]:
        etichetta, coppia = arg.split("=", 1)
        r2, d2 = coppia.split(",", 1)
        print(f"## {etichetta}")
        for nome, percorso in (("registro condiviso", r2), ("docs/decisioni.md", d2)):
            tutte, nuove = cerca_ovunque(percorso, note)
            print(f"   {nome}: righe con le parole cercate {tutte}; assenti da questo ramo {len(nuove)}")
            stampa(nuove)
    return 0


if __name__ == "__main__":
    sys.exit(main())
