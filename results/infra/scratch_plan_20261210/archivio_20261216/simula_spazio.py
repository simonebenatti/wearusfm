#!/usr/bin/env python3
"""Simulazione dello spazio su $WORK e $FAST per la decisione 3 dello storage (16/12/2026, Claude).

Uso: simula_spazio.py <scripts/slurm/archive_scratch_to_work.sbatch> <elenco_file_runs_e_copie.tsv> [soglia in GiB, 60]
Solo file locali; nessuna lettura sul cluster. Stampa i conti per variante (gemelli e doppi confermati o no da sha256) e per
scenario (che cosa si copia, dove e in che ordine), con il punto in cui il job d'archivio si fermerebbe (codice 5).

Quote: lettura delle 18:05:58 del 16/12 (`lfs quota -p`; ../stato_20261216/quote_20261216_1805.txt). Soglia su $WORK: 60 GiB
liberi dopo ogni voce (i 40 di margine dello storage, i 15 delle continuazioni della linea 3 e i 5 della valutazione a 19.618:
testo di Simone del 16/12, documenti di GPT d4972eeb e 1abef094). Su $FAST vale la soglia di 10 GiB fissata poi dallo script B:
questa simulazione non la applica (l'area e' del progetto e la usano undici utenti). `simulazione_spazio_20261216.txt` e'
l'uscita della versione del commit e9c1a9dc, con la soglia di 55 GiB, senza la variante «nessun gemello», senza le scritture
delle linee prima di A e senza il conto delle voci lasciate fuori; `simulazione_spazio_20261216_soglia60.txt` e' quella di
questa versione, e `simulazione_spazio_20261216_soglia55_rifatta.txt` questa versione lanciata con la soglia di 55.
"""
import sys

G = 2**30
KB = 1024
WORK_QUOTA_KB, WORK_USED_KB = 1073741824, 939294556      # 18:05:58
FAST_QUOTA_KB, FAST_USED_KB = 1073741824, 1022449200     # 18:05:58 (progetto 22147512)
SOGLIA_GIB = int(sys.argv[3]) if len(sys.argv) > 3 else 60
SOGLIA_WORK = SOGLIA_GIB * G
SCRITTURE_LINEE = [(14.0, "stime: al piu' 9 GiB di archivi delle continuazioni e 5 della valutazione"),
                   (20.0, "riserve intere: 15 GiB delle continuazioni e 5 della valutazione")]

# Copie d'archivio gia' su $WORK: 4 da 454.381.728 byte e 3 da 4.673.783.740. Gemelli per nome e byte (7) e per i soli byte (4).
GEMELLI_7 = {
    "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt",
    "scaling_49046_20261118/T100-G-300M-39237/checkpoint_predecay.pt",
    "scaling_49046_20261118/T100-G-300M-49046/checkpoint_postdecay.pt",
    "tokenizer_20261103/T100-G/checkpoint_step0019618.pt",
    "consolidation_20261104/T100-G/checkpoint_step0030000.pt",
    "consolidation_20261104/T100-G/checkpoint_predecay.pt",
    "consolidation_20261104/T100-G/checkpoint_postdecay.pt",
}
GEMELLI_11 = GEMELLI_7 | {
    "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint.pt",
    "scaling_49046_20261118/T100-G-300M-39237/checkpoint.pt",
    "scaling_49046_20261118/T100-G-300M-49046/checkpoint.pt",
    "consolidation_20261104/T100-G/checkpoint.pt",
}
# File che non si copierebbero se sha256 li trovasse uguali a un altro .pt scelto (doppi della stessa voce) o, per T100-G del
# tokenizer, alla copia d'archivio dello stesso passo (gemello per i soli byte). Stessa dimensione non vuol dire stesso contenuto.
DOPPI = {
    "scaling_300m_20261104/T100-G-300M-5000/checkpoint_step0005000.pt",
    "tokenizer_20261103/T100-L/checkpoint_step0019618.pt",
    "tokenizer_20261103/T25-L/checkpoint_step0019618.pt",
    "logsquare_20261105/T100-LQ/checkpoint_step0019618.pt",
    "tokenizer_20261103/T100-G/checkpoint.pt",
}
VARIANTI = [("nessun gemello", set()), ("7 gemelli", GEMELLI_7), ("11 gemelli", GEMELLI_11),
            ("11 gemelli e 5 doppi", GEMELLI_11 | DOPPI)]

# Altre richieste di spazio (GiB, dai documenti citati).
CONS_TEST, CONS_KAIFOSH, CONS_ETICHETTE = 34.72, 13.72, 0.46   # copia di conservazione della linea 3 (job 106486, 48,90 GiB)
EMG2POSE_PRETRAINING_GPT = 20.63    # GPT, 8a9c99ba: registrazioni e pose di pretraining lette fra il 19 e il 29/11
EMG2POSE_TEST_EMG = 21.26           # registrazioni di test di emg2pose lette l'ultima volta il 19/11 (5.884 sessioni)


def leggi_specs(percorso):
    testo = open(percorso, encoding="utf-8").read()
    blocco = testo.split("ALL_SPECS=(\n", 1)[1].split("\n)", 1)[0]
    voci = []
    for riga in blocco.splitlines():
        nome, rel, regola, nfile, nbyte = riga.strip().strip('"').split("|")
        voci.append((nome, rel, regola, int(nfile), int(nbyte)))
    return voci


def leggi_tsv(percorso):
    pt = {}
    for riga in open(percorso, encoding="utf-8"):
        if riga.startswith("#") or riga.startswith("voce\t"):
            continue
        voce, regola, rel, nbyte, _ = riga.rstrip("\n").split("\t")
        if regola == "scelti" and rel.endswith(".pt"):
            pt[rel.split("wearusfm_runs/runs/", 1)[1]] = int(nbyte)
    return pt


def per_voce(voci, pt, saltati):
    out = []
    for nome, rel, regola, nfile, nbyte in voci:
        meno = sum(b for p, b in pt.items() if p.split("/")[0] == nome and p in saltati) if regola == "scelti" else 0
        out.append((nome, nbyte - meno))
    return out


def g(x):
    return f"{x / G:7.2f}"


def main():
    voci = leggi_specs(sys.argv[1])
    pt = leggi_tsv(sys.argv[2])
    assert len(voci) == 39 and len(pt) == 54, (len(voci), len(pt))
    tutte = sum(v[4] for v in voci)
    work_libero = (WORK_QUOTA_KB - WORK_USED_KB) * KB
    fast_libero = (FAST_QUOTA_KB - FAST_USED_KB) * KB
    print(f"WORK libero alle 18:05:58: {g(work_libero)} GiB; soglia {g(SOGLIA_WORK)}; sopra la soglia {g(work_libero - SOGLIA_WORK)}")
    print(f"FAST libero alle 18:05:58: {g(fast_libero)} GiB (area del progetto, undici utenti; la soglia di 10 GiB dello script B qui non e' applicata)")
    print(f"archivio: 39 voci, {tutte} byte = {g(tutte)} GiB scelti (piu' pose_stats.json, 7377 byte)")
    for nome, saltati in VARIANTI:
        tot = sum(b for _, b in per_voce(voci, pt, saltati))
        print(f"  {nome + ' (confermati da sha256)':<44}: da copiare {g(tot)} GiB (risparmio {g(tutte - tot)})")
    print()
    scenari = [
        ("S1 solo l'archivio", 0.0, 0.0),
        ("S2 archivio, poi la conservazione della linea 3 tutta su WORK", CONS_TEST + CONS_KAIFOSH + CONS_ETICHETTE, 0.0),
        ("S3 archivio, poi la conservazione senza gli array di kaifosh su WORK", CONS_TEST + CONS_ETICHETTE, 0.0),
        ("S4 (GPT) archivio e kaifosh/etichette su WORK, test su FAST", CONS_KAIFOSH + CONS_ETICHETTE, CONS_TEST),
        ("S5 (GPT) come S4 piu' il pretraining di emg2pose su WORK", CONS_KAIFOSH + CONS_ETICHETTE + EMG2POSE_PRETRAINING_GPT, CONS_TEST),
        ("S6 come S4 piu' le registrazioni di test di emg2pose del 19/11 su WORK", CONS_KAIFOSH + CONS_ETICHETTE + EMG2POSE_TEST_EMG, CONS_TEST),
    ]
    print(f"Archivio PRIMA del resto: WORK libero dopo tutto (GiB) e margine sulla soglia di {SOGLIA_GIB}; FAST libero dopo")
    print(f"{'scenario':<74}" + "".join(f"{n:>24}" for n, _ in VARIANTI) + f"{'FAST dopo':>11}")
    for titolo, work_extra, fast_extra in scenari:
        celle = []
        for _, saltati in VARIANTI:
            dopo = work_libero - sum(b for _, b in per_voce(voci, pt, saltati)) - work_extra * G
            celle.append(f"{g(dopo)} ({(dopo - SOGLIA_WORK) / G:+7.2f})")
        print(f"{titolo:<74}" + "".join(f"{c:>24}" for c in celle) + f"{g(fast_libero - fast_extra * G):>11}")
    print()

    def dove_si_ferma(prima, titolo):
        budget = work_libero - prima * G - SOGLIA_WORK
        print(f"  {titolo}: per l'archivio restano {g(budget)} GiB sopra la soglia")
        for nome, saltati in VARIANTI:
            cum, ferma, n_fuori, gib_fuori = 0, None, 0, 0
            for voce, b in per_voce(voci, pt, saltati):
                if ferma is None and cum + b > budget:
                    ferma = voce
                if ferma is not None:
                    n_fuori, gib_fuori = n_fuori + 1, gib_fuori + b
                else:
                    cum += b
            esito = (f"si ferma davanti a {ferma} dopo {g(cum)} GiB; fuori {n_fuori} voci, {g(gib_fuori)} GiB"
                     if ferma else f"entra tutto ({g(cum)} GiB)")
            print(f"    {nome:<22} {esito}")

    print("Conservazione della linea 3 tutta su WORK PRIMA dell'archivio: dove il job d'archivio si fermerebbe (codice 5)")
    for prima, titolo in [(CONS_TEST + CONS_KAIFOSH + CONS_ETICHETTE, "48,90 GiB su WORK"),
                          (CONS_TEST + CONS_ETICHETTE, "senza kaifosh, 35,18 GiB su WORK"),
                          (CONS_KAIFOSH + CONS_ETICHETTE, "test su FAST, 14,18 GiB su WORK")]:
        dove_si_ferma(prima, titolo)
    print()
    print("Scritture delle linee su WORK fatte PRIMA dell'archivio (la soglia le tiene da parte una seconda volta):")
    for prima, titolo in SCRITTURE_LINEE:
        dove_si_ferma(prima, f"{titolo}, {prima:.0f} GiB")
    print()
    nomi = " | ".join(n for n, _ in VARIANTI)
    print(f"Ordine delle voci e GiB da copiare per voce ({nomi}), cumulati:")
    k_var = range(len(VARIANTI))
    cum = [0 for _ in k_var]
    righe = [per_voce(voci, pt, s) for _, s in VARIANTI]
    for i, (nome, *_r) in enumerate(voci):
        vals = [righe[k][i][1] for k in k_var]
        cum = [cum[k] + vals[k] for k in k_var]
        print(f"  {i + 1:2d} {nome:<34}" + "".join(f"{g(v)}" for v in vals) + "   cum" + "".join(f"{g(c)}" for c in cum))


if __name__ == "__main__":
    main()
