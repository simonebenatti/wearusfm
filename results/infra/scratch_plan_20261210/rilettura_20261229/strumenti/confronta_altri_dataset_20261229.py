#!/usr/bin/env python3
"""Confronta due uscite di letture_processed_atime_20261216.sh, oppure due di letture_raw_atime_20261216.sh (file e GiB per voce e
per data di ultimo accesso; solo metadati), e stampa per ogni voce: se le due letture sono complete, file e GiB totali prima e
ora, file con ultimo accesso fino a una data limite prima e ora, la data di ultimo accesso piu' vecchia ora e da quando supera i
40 giorni. Le uscite hanno solo nomi di dataset, date e conteggi: nessun nome di soggetto o di sessione.

Una voce e' «completa» se chiude con «letta in N s» e non con «ATTENZIONE ... PARZIALE». Solo per le voci complete in tutte e
due le letture il confronto dei totali dice qualcosa sui file spariti; i GiB delle uscite sono arrotondati a due decimali per
data, quindi il confronto dei GiB vale entro l'arrotondamento.

Uso: python3 -I confronta_altri_dataset_20261229.py <uscita precedente> <uscita nuova> [data limite, predefinita 2026-11-12]
"""
import datetime
import re
import sys


def leggi(percorso):
    voci, voce, testa = {}, None, []
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        if riga.startswith("# Letture su Leonardo") or riga.startswith("# fine letture"):
            testa.append(riga)
            continue
        m = re.match(r"^-- (\S+)$", riga)
        if m:
            voce = m.group(1)
            voci[voce] = {"A": {}, "M": {}, "stato": "senza riga di chiusura", "secondi": None}
            continue
        if voce is None:
            continue
        m = re.match(r"^\s+(?:([AM]) )?(\d{4}-\d{2}-\d{2}) file=(\d+) GiB=([0-9.]+)$", riga)
        if m:
            voci[voce][m.group(1) or "A"][m.group(2)] = (int(m.group(3)), float(m.group(4)))
            continue
        m = re.match(r"^\s+letta in (\d+) s$", riga)
        if m:
            voci[voce]["stato"], voci[voce]["secondi"] = "completa", int(m.group(1))
            continue
        m = re.match(r"^\s+ATTENZIONE: tempo massimo raggiunto \((\d+) s\)", riga)
        if m:
            voci[voce]["stato"], voci[voce]["secondi"] = "PARZIALE", int(m.group(1))
            continue
        if riga.strip() and not riga.startswith("#"):
            voci[voce].setdefault("altre", []).append(riga.strip())
    return voci, testa


def piu40(d):
    return (datetime.date.fromisoformat(d) + datetime.timedelta(days=40)).isoformat()


def tot(tab):
    return sum(n for n, _ in tab.values()), sum(g for _, g in tab.values())


def main():
    prima, tp = leggi(sys.argv[1])
    ora, tn = leggi(sys.argv[2])
    limite = sys.argv[3] if len(sys.argv) > 3 else "2026-11-12"
    print("# confronta_altri_dataset_20261229.py, sul Mac: solo nomi di dataset, date e conteggi")
    print("lettura precedente: " + " | ".join(tp))
    print("lettura nuova: " + " | ".join(tn))
    print(f"data limite: {limite} (file con ultimo accesso fino a quel giorno)")
    print(f"voci: prima {len(prima)}, ora {len(ora)}; solo prima: {sorted(set(prima) - set(ora)) or 'nessuna'}; "
          f"solo ora: {sorted(set(ora) - set(prima)) or 'nessuna'}")
    confrontabili = uguali = meno = piu = 0
    for v in sorted(set(prima) | set(ora)):
        p, o = prima.get(v), ora.get(v)
        if p is None or o is None:
            print(f"{v}: presente solo in una lettura")
            continue
        np_, gp = tot(p["A"])
        no, go = tot(o["A"])
        vp = sum(n for d, (n, _) in p["A"].items() if d <= limite)
        vo = sum(n for d, (n, _) in o["A"].items() if d <= limite)
        gvo = sum(g for d, (_, g) in o["A"].items() if d <= limite)
        vecchia = min(o["A"]) if o["A"] else None
        riga = (f"{v}: prima {p['stato']} ({p['secondi']} s), ora {o['stato']} ({o['secondi']} s); "
                f"file prima {np_}, ora {no}; GiB prima {gp:.2f}, ora {go:.2f}; "
                f"file con ultimo accesso fino al {limite}: prima {vp}, ora {vo} ({gvo:.2f} GiB)")
        if vecchia:
            riga += f"; ultimo accesso piu' vecchio ora {vecchia} (40 giorni dal {piu40(vecchia)})"
        if p["stato"] == "completa" and o["stato"] == "completa":
            confrontabili += 1
            if no == np_:
                uguali += 1
                riga += "; TOTALE UGUALE"
            elif no < np_:
                meno += 1
                riga += f"; FILE IN MENO: {np_ - no}"
            else:
                piu += 1
                riga += f"; file in piu': {no - np_}"
        else:
            riga += "; totali non confrontabili (almeno una lettura parziale)"
        print(riga)
        print("    date ora (ultimo accesso): " + (", ".join(f"{d}: {n} file, {g:.2f} GiB" for d, (n, g) in sorted(o["A"].items())) or "nessun file contato"))
        if o["M"]:
            print("    date ora (modifica): " + ", ".join(f"{d}: {n} file, {g:.2f} GiB" for d, (n, g) in sorted(o["M"].items())))
        for extra in o.get("altre", []):
            print(f"    riga non riconosciuta nella lettura nuova: {extra}")
    print(f"voci complete in tutte e due le letture: {confrontabili}; con totale uguale {uguali}, con file in meno {meno}, con file in piu' {piu}")
    tutti_ora = [d for o in ora.values() for d in o["A"]]
    if tutti_ora:
        print(f"ultimo accesso piu' vecchio fra tutte le voci della lettura nuova: {min(tutti_ora)} (40 giorni dal {piu40(min(tutti_ora))})")


if __name__ == "__main__":
    main()
