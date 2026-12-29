#!/usr/bin/env python3
"""Per ogni dataset di data/processed completo in tutte e due le letture (escluse le due cartelle di emg2pose, che hanno il
confronto file per file), stampa i file per data di ultimo accesso nella lettura precedente e in quella nuova, e controlla
quanti file sono passati alla data indicata (predefinita 2026-12-26). Sono conteggi per data, non un confronto file per file:
dicono quanti file hanno una certa data, non quali.

Uso: python3 -I date_altri_dataset_20261229.py <uscita precedente> <uscita nuova> [data, predefinita 2026-12-26]
Codice 0 se per ogni dataset i file alla data indicata sono tanti quanti i file che nella lettura precedente avevano una data
fino al 2026-12-02; 1 altrimenti.
"""
import re
import sys


def leggi(percorso):
    voci, voce = {}, None
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        m = re.match(r"^-- (\S+)$", riga)
        if m:
            voce = m.group(1)
            voci[voce] = {"date": {}, "completa": False}
            continue
        if voce is None:
            continue
        m = re.match(r"^\s+(\d{4}-\d{2}-\d{2}) file=(\d+) GiB=([0-9.]+)$", riga)
        if m:
            voci[voce]["date"][m.group(1)] = (int(m.group(2)), float(m.group(3)))
            continue
        if re.match(r"^\s+letta in (\d+) s$", riga):
            voci[voce]["completa"] = True
    return voci


def main():
    prima, ora = leggi(sys.argv[1]), leggi(sys.argv[2])
    data = sys.argv[3] if len(sys.argv) > 3 else "2026-12-26"
    soglia = "2026-12-02"
    problemi = 0
    tot_1112 = tot_0212 = tot_data = tot_dopo_prima = tot_dopo_ora = 0
    n = 0
    print(f"# file per data di ultimo accesso: lettura precedente -> lettura nuova; data controllata {data}; soglia {soglia}")
    for voce in sorted(set(prima) & set(ora)):
        if voce in ("emg2pose", "emg2pose_pose"):
            continue
        a, b = prima[voce], ora[voce]
        if not (a["completa"] and b["completa"]):
            print(f"-- {voce}: non completa in tutte e due le letture, saltata")
            continue
        n += 1
        fino = sum(k for d, (k, _) in a["date"].items() if d <= soglia)
        al_1112 = sum(k for d, (k, _) in a["date"].items() if d <= "2026-11-12")
        fra = fino - al_1112
        dopo_prima = sum(k for d, (k, _) in a["date"].items() if d > soglia)
        alla_data = b["date"].get(data, (0, 0.0))[0]
        prima_della_data = sum(k for d, (k, _) in b["date"].items() if d < data)
        dopo_ora = sum(k for d, (k, _) in b["date"].items() if d > data)
        esito = "UGUALE" if (alla_data == fino and dopo_ora == dopo_prima and prima_della_data == 0) else "DIVERSO"
        if voce == "kaifosh":
            # per kaifosh gli array restano alla data vecchia: si dichiara a parte
            esito = "A PARTE (array fermi)"
        elif esito != "UGUALE":
            problemi += 1
        if voce != "kaifosh":
            tot_1112 += al_1112
            tot_0212 += fra
            tot_data += alla_data
            tot_dopo_prima += dopo_prima
            tot_dopo_ora += dopo_ora
        print(f"-- {voce}: {esito}")
        print("   prima: " + ", ".join(f"{d} file={k}" for d, (k, _) in sorted(a["date"].items())))
        print("   ora:   " + ", ".join(f"{d} file={k}" for d, (k, _) in sorted(b["date"].items())))
        print(f"   prima fino al 2026-11-12: {al_1112}; prima fra il 2026-11-13 e il {soglia}: {fra}; ora al {data}: {alla_data}; "
              f"ora prima del {data}: {prima_della_data}; prima dopo il {soglia}: {dopo_prima}; ora dopo il {data}: {dopo_ora}")
    print(f"# dataset confrontati: {n} (kaifosh a parte)")
    print(f"# senza kaifosh: prima fino al 2026-11-12: {tot_1112}; prima fra il 2026-11-13 e il {soglia}: {tot_0212}; "
          f"ora al {data}: {tot_data}; prima dopo il {soglia}: {tot_dopo_prima}; ora dopo il {data}: {tot_dopo_ora}")
    print(f"PROBLEMI: {problemi}")
    return 1 if problemi else 0


if __name__ == "__main__":
    sys.exit(main())
