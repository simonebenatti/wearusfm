#!/usr/bin/env python3
"""Decisione 3 del piano storage: pesi delle opzioni di copia dei checkpoint di `runs/`, dalla lettura del 16/12/2026.

Uso: tabella_decisione3.py <uscita di letture_decisione3_20261216.sh>
Legge solo quel file (nessun accesso al cluster) e stampa: totali, opzioni, spazio che resta su WORK, tabella per cartella.
Le classi (collaudo, gemello di una copia su WORK) sono scritte qui sotto: la prima viene da `elenco_scratch.md`, sezione B,
la seconda dal confronto per nome e per byte con le copie lette su WORK; l'identita' vera si prova solo con sha256.
"""
import collections
import sys

G = 2**30
COLLAUDI = ("w1gd_1410", "w1cat_1510", "w1pf_1510", "w1_psd_0710", "step1_smoke_0710", "rvq_diag_channel_0410",
            "infra1_ddp_1210", "pilot_obiettivi_collaudo", "w1arm_collaudo", "pilot_posa_collaudo", "w1_collaudo_0710")
NOVEMBRE = ("scaling_300m_20261104", "scaling_49046_20261118", "consolidation_20261104", "tokenizer_20261103", "logsquare_20261105")
OTTOBRE = ("w1cal", "w1arm", "pilot_obiettivi", "pilot_posa", "step1_ab_0810", "sanity_0410")
# file di SCRATCH che hanno su WORK una copia con lo stesso passo nel nome e gli stessi byte
GEMELLI_PER_NOME = {
    "consolidation_20261104/T100-G/checkpoint_postdecay.pt": "results/consolidation_20261104/continuation/checkpoints/checkpoint_postdecay.pt",
    "consolidation_20261104/T100-G/checkpoint_predecay.pt": "results/consolidation_20261104/continuation/checkpoints/checkpoint_predecay.pt",
    "consolidation_20261104/T100-G/checkpoint_step0030000.pt": "results/consolidation_20261104/continuation/checkpoints/checkpoint_step0030000.pt",
    "tokenizer_20261103/T100-G/checkpoint_step0019618.pt": "results/consolidation_20261104/continuation/checkpoints/checkpoint_step0019618.pt",
    "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt": "results/scaling_49046_20261118/archive/checkpoint_19618.pt",
    "scaling_49046_20261118/T100-G-300M-39237/checkpoint_predecay.pt": "results/scaling_49046_20261118/archive/checkpoint_39237.pt",
    "scaling_49046_20261118/T100-G-300M-49046/checkpoint_postdecay.pt": "results/scaling_49046_20261118/archive/checkpoint_49046.pt",
}
# `checkpoint.pt` di fine run: forse uguale all'ultimo stato con nome (da provare con sha256, qui NON dato per certo)
GEMELLI_FORSE = (
    "consolidation_20261104/T100-G/checkpoint.pt",
    "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint.pt",
    "scaling_49046_20261118/T100-G-300M-39237/checkpoint.pt",
    "scaling_49046_20261118/T100-G-300M-49046/checkpoint.pt",
)


def leggi(percorso):
    righe, quote, copie, dentro, sezione = [], [], {}, False, ""
    for riga in open(percorso, encoding="utf-8"):
        riga = riga.rstrip("\n")
        if riga.startswith("## "):
            sezione = riga[3:5]
            dentro = riga.startswith("## 1)")
            continue
        if sezione == "0)" and riga.strip() and riga.split()[0].isdigit():
            quote.append([int(x) for x in riga.split()[:2]])
        if sezione == "3)":
            if riga.startswith("-- results/"):
                cartella = riga[3:]
            f = riga.split("\t")
            if len(f) == 3 and f[0].isdigit():
                copie[cartella + "/" + f[2]] = int(f[0])
        if dentro:
            f = riga.split("\t")
            if len(f) == 4 and f[0].isdigit():
                righe.append((int(f[0]), f[1], f[2], f[3]))
    return righe, quote, copie


def main():
    righe, quote, copie = leggi(sys.argv[1])
    per_nome = {r[3]: r for r in righe}
    tot = sum(r[0] for r in righe)
    coll = sum(r[0] for r in righe if r[3].split("/")[0] in COLLAUDI)
    ncoll = sum(1 for r in righe if r[3].split("/")[0] in COLLAUDI)
    for s, w in GEMELLI_PER_NOME.items():
        assert s in per_nome, s
        assert w in copie, w
        assert per_nome[s][0] == copie[w], (s, per_nome[s][0], copie[w])
    for s in GEMELLI_FORSE:
        assert s in per_nome, s
    gn = sum(per_nome[s][0] for s in GEMELLI_PER_NOME)
    gf = sum(per_nome[s][0] for s in GEMELLI_FORSE)
    (w_usati, w_quota), (f_usati, f_quota) = quote
    w_liberi, f_liberi = (w_quota - w_usati) / 2**20, (f_quota - f_usati) / 2**20
    print(f"file {len(righe)}; byte {tot}; GiB {tot / G:.2f}")
    print(f"WORK: usati {w_usati} kB su {w_quota}; liberi {w_liberi:.2f} GiB | FAST: usati {f_usati} kB su {f_quota}; liberi {f_liberi:.2f} GiB")
    print(f"collaudi: {len(COLLAUDI)} cartelle, {ncoll} file, {coll / G:.2f} GiB")
    print(f"gemelli per nome e byte di copie su WORK: {len(GEMELLI_PER_NOME)} file, {gn / G:.2f} GiB")
    print(f"`checkpoint.pt` forse uguali a quei gemelli: {len(GEMELLI_FORSE)} file, {gf / G:.2f} GiB")
    print()
    print("| Opzione | GiB da copiare | Liberi su WORK dopo |")
    print("|---|---:|---:|")
    for nome, v in (("tutto", tot), ("tutto meno i collaudi", tot - coll),
                    ("meno i collaudi e i 7 gemelli per nome", tot - coll - gn),
                    ("meno i collaudi e gli 11 gemelli (se sha256 conferma i 4 `checkpoint.pt`)", tot - coll - gn - gf)):
        print(f"| {nome} | {v / G:.1f} | {w_liberi - v / G:.1f} |")
    print()
    date = collections.defaultdict(lambda: [0, 0])
    for b, _m, a, _p in righe:
        date[a][0] += 1
        date[a][1] += b
    print("| Ultimo accesso | File | GiB |")
    print("|---|---:|---:|")
    for a, (n, b) in sorted(date.items()):
        print(f"| {a} | {n} | {b / G:.2f} |")
    print()
    top = collections.defaultdict(lambda: [0, 0, set(), 0, set()])
    for b, _m, a, p in righe:
        k = p.split("/")[0]
        t = top[k]
        t[0] += b
        t[1] += 1
        t[2].add(a)
        if p in GEMELLI_PER_NOME or p in GEMELLI_FORSE:
            t[3] += b
        t[4].add(p.split("/")[1] if p.count("/") >= 2 else "")
    print("| Cartella | GiB | File | Run dentro | Accesso piu' vecchio | Classe | Di cui gemelli di copie su WORK (GiB) |")
    print("|---|---:|---:|---:|---|---|---:|")
    for k, t in sorted(top.items(), key=lambda x: -x[1][0]):
        classe = "collaudo" if k in COLLAUDI else "da tenere"
        print(f"| `{k}` | {t[0] / G:.2f} | {t[1]} | {len(t[4] - {''}) or 1} | {min(t[2])} | {classe} | {t[3] / G:.2f} |")
    print()
    tenere = sum(t[0] for k, t in top.items() if k not in COLLAUDI)
    print(f"somma delle cartelle «da tenere»: {tenere / G:.2f} GiB; somma dei collaudi: {coll / G:.2f} GiB; totale {tot / G:.2f} GiB")
    print()
    # Fasce (aggiunta del 16/12 dopo la lettura dei documenti): training delle linee di novembre, training di ottobre, collaudi.
    fasce = (("novembre (linee in corso)", NOVEMBRE), ("ottobre (finestra 1 e pilot)", OTTOBRE), ("collaudi e prove tecniche", COLLAUDI))
    assert set(NOVEMBRE) | set(OTTOBRE) | set(COLLAUDI) == set(top), sorted(set(top) - set(NOVEMBRE) - set(OTTOBRE) - set(COLLAUDI))
    print("| Fascia | Cartelle | File | GiB | Gemelli per nome (GiB) | `checkpoint.pt` forse gemelli (GiB) | Da copiare: minimo-massimo (GiB) |")
    print("|---|---:|---:|---:|---:|---:|---|")
    netti = {}
    for nome, cartelle in fasce:
        b = sum(top[k][0] for k in cartelle)
        n = sum(top[k][1] for k in cartelle)
        g1 = sum(per_nome[s][0] for s in GEMELLI_PER_NOME if s.split("/")[0] in cartelle)
        g2 = sum(per_nome[s][0] for s in GEMELLI_FORSE if s.split("/")[0] in cartelle)
        netti[nome] = (b - g1 - g2, b - g1, b)
        print(f"| {nome} | {len(cartelle)} | {n} | {b / G:.2f} | {g1 / G:.2f} | {g2 / G:.2f} | {(b - g1 - g2) / G:.2f}-{(b - g1) / G:.2f} |")
    print()
    nov, ott = netti["novembre (linee in corso)"], netti["ottobre (finestra 1 e pilot)"]
    print("| Pacchetto | Da copiare se sha256 conferma gli 11 gemelli | Se conferma solo i 7 per nome | Se non ne conferma nessuno |")
    print("|---|---:|---:|---:|")
    for nome, v in (("novembre + ottobre", tuple(a + b for a, b in zip(nov, ott))), ("solo novembre", nov)):
        print(f"| {nome}: GiB da copiare | {v[0] / G:.2f} | {v[1] / G:.2f} | {v[2] / G:.2f} |")
        print(f"| {nome}: liberi su WORK dopo | {w_liberi - v[0] / G:.2f} | {w_liberi - v[1] / G:.2f} | {w_liberi - v[2] / G:.2f} |")
    if len(sys.argv) > 2:
        # secondo argomento: byte dei file di data/processed fermi al giro del 12/11 (parti di test, benchmark, etichette)
        t = int(sys.argv[2])
        print()
        print(f"dati di test, benchmark ed etichette fermi al 12/11: {t} byte, {t / G:.2f} GiB")
        print("| Pacchetto | Da copiare: 11 gemelli confermati | 7 confermati | nessuno | Liberi su WORK dopo: 11 | 7 | nessuno |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        zero = (0, 0, 0)
        for nome, ck, dati in (("A. checkpoint di novembre", nov, 0), ("B. A + dati di test", nov, t),
                               ("C. A + checkpoint di ottobre", tuple(a + b for a, b in zip(nov, ott)), 0),
                               ("D. A + dati di test + checkpoint di ottobre", tuple(a + b for a, b in zip(nov, ott)), t),
                               ("solo i checkpoint di ottobre", tuple(ott), 0), ("solo i dati di test", zero, t)):
            v = [(x + dati) / G for x in ck]
            print(f"| {nome} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {w_liberi - v[0]:.2f} | {w_liberi - v[1]:.2f} | {w_liberi - v[2]:.2f} |")
        print(f"FAST: liberi {f_liberi:.2f} GiB; dopo i soli checkpoint di ottobre {f_liberi - ott[2] / G:.2f}; dopo i soli dati di test {f_liberi - t / G:.2f}")
        if len(sys.argv) > 3:
            # terzo argomento: byte di un solo stato finale per run di ottobre (da stati_finali_ottobre.py)
            o1 = int(sys.argv[3])
            print()
            print(f"ottobre ridotto a un solo stato finale per run: {o1} byte, {o1 / G:.2f} GiB (invece di {ott[2] / G:.2f})")
            print("| Pacchetto | Da copiare: 11 gemelli confermati | 7 confermati | nessuno | Liberi su WORK dopo: 11 | 7 | nessuno |")
            print("|---|---:|---:|---:|---:|---:|---:|")
            for nome, dati in (("E. A + ottobre ridotto", 0), ("F. A + ottobre ridotto + dati di test", t)):
                v = [(x + o1 + dati) / G for x in nov]
                print(f"| {nome} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {w_liberi - v[0]:.2f} | {w_liberi - v[1]:.2f} | {w_liberi - v[2]:.2f} |")


if __name__ == "__main__":
    main()
