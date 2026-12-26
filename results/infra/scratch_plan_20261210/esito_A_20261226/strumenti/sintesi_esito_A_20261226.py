#!/usr/bin/env python3
"""Controllo indipendente, sul Mac, delle ricevute e dei manifest di A (STORAGE-ARCHIVE-20261216-a1 = job 426432).

Uso: python3 -I sintesi_esito_A_20261226.py <cartella storage_archive_20261216 copiata sul Mac> <log del job> <uscita>

Per ognuna delle voci elencate nel log (righe 'voce NOME (REGOLA, PERCORSO): DA COPIARE (...)'), legge la ricevute
<voce>.archive.receipt.txt e controlla:
  1. prima riga 'stato: ARCHIVIATA';
  2. gli sha256 dei manifest scritti nella ricevuta sono quelli dei file copiati sul Mac;
  3. sorgente = copiati + gemelli + doppi, riga per riga, per gli sha256 (.source.sha256 / .copy.sha256 / .twins / .doppi)
     e per le dimensioni (.source.sizes / .copy.sizes); cartelle della sorgente uguali a quelle della copia;
  4. file e byte della sorgente uguali agli attesi del log; file e byte copiati uguali alla riga della ricevuta e alla riga
     ARCHIVIATA del log; gemelli e doppi uguali ai conteggi della ricevuta;
  5. i sei sha256 registrati (PROPOSTA.md del 16/12, sezione 6) nella sorgente della voce in cui sono attesi;
  6. (aggiunti dopo la rilettura del 27/12) stessi percorsi in .sha256 e .sizes, per la sorgente e per la copia; ogni doppio
     rimanda a un file copiato con lo stesso sha256 e gli stessi byte; ogni gemello rimanda a una delle copie d'archivio su WORK
     elencate nel log, con gli stessi byte (il contenuto della copia su WORK non si rilegge sul Mac: lo rilegge il job, riga
     'verifiche' delle ricevute); 39 voci, tante quante le ricevute e le righe 'voce ... DA COPIARE' del log; ricevuta del file
     unico: prima riga 'stato: COPIATO', 7377 byte, sha256 della sorgente e della copia uguali a quello fissato;
  7. (aggiunti dopo la seconda rilettura del 27/12) nomi delle voci del log tutti diversi e uguali ai nomi delle ricevute; seconda
     riga di ogni ricevuta (anche del file unico) con il job 426432, il commit e lo sha256 dello script firmati; per ogni gemello,
     sha256 e byte uguali a quelli che il log scrive per la copia d'archivio su WORK a cui rimanda (righe 'gemelli: copia
     d'archivio ...'); totale della sorgente uguale ai valori firmati, 81.896 file e 61.154.001.207 byte.
Scrive solo conteggi, byte, sha256 dei manifest ed esiti; per le voci di contorno nessun percorso di file. Per i sei sha256
registrati riporta il percorso del checkpoint dentro la voce (cartelle dei run, nessun dato).
"""
import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

REGISTRATI = [
    ("96f87035520e291e1d96920722ae89bd440b4e5c5cbb335b7a04d65e75bfc229", "pilot_posa B19618", "pilot_posa"),
    ("ee78d2a96264322258f73b2b3b249c800b76276fb557f5023c5d76830b243e29", "R3C", "pilot_posa"),
    ("a31c895061c1f273eaac2d796fc00cf76cffa4318b521a20be4d6ba65b63a056", "T100-G 19618", "tokenizer_20261103"),
    ("5369425f92096f5e4763da5137f1983a3809ef15433c4811736ce287a3eaa5e1", "predecay", "consolidation_20261104"),
    ("bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490", "postdecay", "consolidation_20261104"),
    ("37279995d0d484e241b032eb9b6b23a31c16a5947a0e2cf0c575da0cb70641aa", "300M-5000", "scaling_300m_20261104"),
]
JOB, COMMIT, SHA_SCRIPT = "426432", "b74b91c58da509357d3b43e1871f99519e78816f", "b468209ffd604302252314ab204ce3e37f57088084459d9809e024fbe488e374"
RX_JOB = re.compile(rf"^job: {JOB} su \S+, \d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d CET; commit atteso: {COMMIT}; sha256 dello script: {SHA_SCRIPT}$")
TOT_FIRMATO = (81896, 61154001207)
MANIFEST = ["source.sizes", "source.dirs", "source.sha256", "copy.sizes", "copy.dirs", "copy.sha256", "twins", "doppi"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def righe(p):
    t = p.read_text(encoding="utf-8", errors="surrogateescape")
    return [r for r in t.split("\n") if r != ""]


def main():
    d, log, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    L = righe(log)
    voci = []
    rx = re.compile(r"^voce (\S+) \((\S+), [^)]*\): DA COPIARE \((\d+) file scelti, (\d+) byte; attesi (\d+) file, (\d+) byte;")
    for r in L:
        m = rx.match(r)
        if m:
            voci.append((m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))))
    arch = {}
    rxa = re.compile(r"^ARCHIVIATA: (\S+), (\d+) file copiati \((\d+) byte\), (\d+) gia' su WORK, (\d+) doppi;")
    for r in L:
        m = rxa.match(r)
        if m:
            arch[m.group(1)] = tuple(int(x) for x in m.groups()[1:])
    rxr = re.compile(r"^file scelti della sorgente: (\d+); copiati: (\d+), (\d+) byte; non copiati perche' identici \(byte e sha256\) "
                     r"a file gia' su WORK: (\d+); perche' identici a un altro file copiato della stessa voce: (\d+)$")
    copie_work = {}
    for r in L:
        m = re.match(r"^copia d'archivio su WORK: (\S+) \((\d+) byte\)$", r)
        if m:
            copie_work[m.group(1)] = m.group(2)
    esiti, problemi = [], []
    sha_work = {}
    for r in L:
        m = re.match(r"^gemelli: copia d'archivio (\S+): (\d+) byte, sha256 ([0-9a-f]{64})$", r)
        if m:
            if sha_work.get(m.group(1), (m.group(2), m.group(3))) != (m.group(2), m.group(3)):
                problemi.append("una copia d'archivio su WORK ha due sha256 o due dimensioni diverse nel log")
            sha_work[m.group(1)] = (m.group(2), m.group(3))
    if sorted(sha_work) != sorted(copie_work) or any(sha_work[k][0] != copie_work[k] for k in sha_work if k in copie_work):
        problemi.append("copie d'archivio su WORK: righe 'gemelli: copia d'archivio' diverse dalle righe 'copia d'archivio su WORK'")
    nomi = [v[0] for v in voci]
    if len(set(nomi)) != len(nomi):
        problemi.append("nomi di voce ripetuti fra le righe 'voce ... DA COPIARE' del log")
    nomi_ric = sorted(x.name[: -len(".archive.receipt.txt")] for x in d.glob("*.archive.receipt.txt"))
    if sorted(nomi) != nomi_ric:
        problemi.append("nomi delle voci del log diversi dai nomi delle ricevute")
    righe_voce = [r for r in L if r.startswith("voce ") and "DA COPIARE" in r]
    if len(righe_voce) != len(voci):
        problemi.append(f"righe 'voce ... DA COPIARE' nel log: {len(righe_voce)}, lette dalla regex: {len(voci)}")
    if len(voci) != 39:
        problemi.append(f"voci lette dal log: {len(voci)} invece di 39")
    n_ricevute = len(list(d.glob("*.archive.receipt.txt")))
    if n_ricevute != len(voci):
        problemi.append(f"ricevute delle voci nella cartella: {n_ricevute}, voci del log: {len(voci)}")
    tot = {"scelti": 0, "byte_scelti": 0, "copiati": 0, "byte_copiati": 0, "gemelli": 0, "byte_gemelli": 0, "doppi": 0, "byte_doppi": 0}
    sorg_sha = {}
    for nome, regola, n_sc, b_sc, n_att, b_att in voci:
        rc = d / f"{nome}.archive.receipt.txt"
        R = righe(rc)
        p = []
        if R[0] != "stato: ARCHIVIATA":
            p.append(f"prima riga: {R[0]!r}")
        if len(R) < 2 or not RX_JOB.match(R[1]):
            p.append("seconda riga della ricevuta senza il job, il commit e lo sha256 dello script firmati")
        dich = {}
        for r in R:
            m = re.match(r"^([0-9a-f]{64})  (\S+)$", r)
            if m and m.group(2).startswith(nome + "."):
                dich[m.group(2)[len(nome) + 1:]] = m.group(1)
        for k in MANIFEST:
            if k not in dich:
                p.append(f"ricevuta senza lo sha256 di .{k}")
            elif sha_file(d / f"{nome}.{k}") != dich[k]:
                p.append(f".{k}: sha256 diverso da quello della ricevuta")
        conteggi = [m for m in (rxr.match(r) for r in R) if m]
        if len(conteggi) != 1:
            p.append(f"righe dei conteggi della ricevuta trovate: {len(conteggi)} invece di 1")
            esiti.append((nome, regola, "-", "-", "-", "-", "-", "-", "PROBLEMI"))
            problemi += [f"{nome}: {x}" for x in p]
            continue
        r_sc, r_cop, r_bcop, r_gem, r_dop = (int(x) for x in conteggi[0].groups())
        ssha = righe(d / f"{nome}.source.sha256")
        csha = righe(d / f"{nome}.copy.sha256")
        ssz = righe(d / f"{nome}.source.sizes")
        csz = righe(d / f"{nome}.copy.sizes")
        tw = [r.split("  ") for r in righe(d / f"{nome}.twins")]
        dp = [r.split("  ") for r in righe(d / f"{nome}.doppi")]
        if any(len(x) != 4 for x in tw + dp):
            p.append("righe di .twins o .doppi con un numero di campi diverso da 4")
        s_pairs = [tuple(r.split("  ", 1)) for r in ssha]
        c_pairs = [tuple(r.split("  ", 1)) for r in csha]
        t_pairs = [(x[0], x[1]) for x in tw]
        d_pairs = [(x[0], x[1]) for x in dp]
        if sorted(s_pairs) != sorted(c_pairs + t_pairs + d_pairs):
            p.append("sha256: sorgente diversa da copiati + gemelli + doppi")
        if len(set(x[1] for x in s_pairs)) != len(s_pairs):
            p.append("percorsi ripetuti nella sorgente")
        s_sz = [tuple(r.split(" ", 1)) for r in ssz]
        c_sz = [tuple(r.split(" ", 1)) for r in csz]
        t_sz = [(x[3], x[1]) for x in tw]
        d_sz = [(x[3], x[1]) for x in dp]
        if sorted(s_sz) != sorted(c_sz + t_sz + d_sz):
            p.append("dimensioni: sorgente diversa da copiati + gemelli + doppi")
        if righe(d / f"{nome}.source.dirs") != righe(d / f"{nome}.copy.dirs"):
            p.append("cartelle della sorgente diverse da quelle della copia")
        # stessi percorsi negli elenchi degli sha256 e delle dimensioni, per la sorgente e per la copia
        if sorted(x[1] for x in s_pairs) != sorted(x[1] for x in s_sz):
            p.append("sorgente: percorsi di .source.sha256 diversi da quelli di .source.sizes")
        if sorted(x[1] for x in c_pairs) != sorted(x[1] for x in c_sz):
            p.append("copia: percorsi di .copy.sha256 diversi da quelli di .copy.sizes")
        # ogni doppio rimanda a un file copiato, con lo stesso sha256 e gli stessi byte
        c_sha_d, c_sz_d = dict((x[1], x[0]) for x in c_pairs), dict((x[1], x[0]) for x in c_sz)
        for x in dp:
            if len(x) == 4 and (c_sha_d.get(x[2]) != x[0] or c_sz_d.get(x[2]) != x[3]):
                p.append("un doppio rimanda a un file che non e' fra i copiati con lo stesso sha256 e gli stessi byte")
        # ogni gemello rimanda a una delle copie d'archivio su WORK elencate nel log, con gli stessi byte
        for x in tw:
            if len(x) == 4 and copie_work.get(x[2]) != x[3]:
                p.append("un gemello rimanda a una copia su WORK che non e' fra quelle del log con gli stessi byte")
            if len(x) == 4 and sha_work.get(x[2]) != (x[3], x[0]):
                p.append("un gemello ha sha256 o byte diversi da quelli che il log scrive per la sua copia d'archivio")
        n_s, b_s = len(s_sz), sum(int(x[0]) for x in s_sz)
        n_c, b_c = len(c_sz), sum(int(x[0]) for x in c_sz)
        n_t, b_t = len(tw), sum(int(x[3]) for x in tw)
        n_d, b_d = len(dp), sum(int(x[3]) for x in dp)
        if (n_s, b_s) != (n_att, b_att) or (n_s, b_s) != (n_sc, b_sc):
            p.append(f"sorgente {n_s} file / {b_s} byte, attesi {n_att} / {b_att}")
        if (n_c, b_c, n_t, n_d) != (r_cop, r_bcop, r_gem, r_dop) or n_s != r_sc:
            p.append("conteggi dei manifest diversi da quelli della ricevuta")
        if arch.get(nome) != (n_c, b_c, n_t, n_d):
            p.append(f"riga ARCHIVIATA del log diversa: {arch.get(nome)}")
        for h, _, _ in REGISTRATI:
            for sh, pa in s_pairs:
                if sh == h:
                    sorg_sha.setdefault(h, []).append((nome, pa))
        tot["scelti"] += n_s; tot["byte_scelti"] += b_s
        tot["copiati"] += n_c; tot["byte_copiati"] += b_c
        tot["gemelli"] += n_t; tot["byte_gemelli"] += b_t
        tot["doppi"] += n_d; tot["byte_doppi"] += b_d
        esiti.append((nome, regola, n_s, b_s, n_c, b_c, n_t, n_d, "ok" if not p else "PROBLEMI"))
        problemi += [f"{nome}: {x}" for x in p]
    if (tot["scelti"], tot["byte_scelti"]) != TOT_FIRMATO:
        problemi.append(f"totale della sorgente {tot['scelti']} file, {tot['byte_scelti']} byte; firmati {TOT_FIRMATO[0]}, {TOT_FIRMATO[1]}")
    fu = righe(d / "file_unico_pose_stats.receipt.txt")
    FU_SHA = "757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e"
    fu_byte = [r for r in fu if r.startswith("byte:")]
    if fu[0] != "stato: COPIATO":
        problemi.append(f"file unico: prima riga {fu[0]!r}")
    if len(fu) < 2 or not RX_JOB.match(fu[1]):
        problemi.append("file unico: seconda riga senza il job, il commit e lo sha256 dello script firmati")
    if fu_byte != [f"byte: 7377; sha256 della sorgente e della copia: {FU_SHA}; sha256 atteso: {FU_SHA}"]:
        problemi.append("file unico: riga dei byte e degli sha256 diversa dall'attesa (7377 byte, sha256 fissato)")
    out_r = ["# Controllo indipendente sul Mac delle ricevute e dei manifest di A (job 426432), sintesi_esito_A_20261226.py",
             f"# eseguito sul Mac: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             f"# voci lette dal log: {len(voci)} (righe 'voce ... DA COPIARE': {len(righe_voce)}); ricevute delle voci nella cartella: {n_ricevute}; "
             f"copie d'archivio su WORK elencate nel log: {len(copie_work)}, con lo sha256: {len(sha_work)}",
             "# colonne: voce | regola | file e byte della sorgente | copiati (file, byte) | gemelli gia' su WORK | doppi | esito"]
    for e in esiti:
        out_r.append(" | ".join(str(x) for x in e))
    out_r.append(f"TOTALE: sorgente {tot['scelti']} file, {tot['byte_scelti']} byte; copiati {tot['copiati']} file, {tot['byte_copiati']} byte; "
                 f"gemelli {tot['gemelli']} file, {tot['byte_gemelli']} byte; doppi {tot['doppi']} file, {tot['byte_doppi']} byte")
    out_r.append(f"file unico (controllati prima riga, byte e sha256): {fu[0]}; " + "; ".join(fu_byte))
    out_r.append("# i sei sha256 registrati: voce e percorso nella sorgente; dove sta la copia (copiato, gemello gia' su WORK, doppio)")
    for h, etich, attesa in REGISTRATI:
        trovati = sorg_sha.get(h, [])
        if not trovati:
            out_r.append(f"{h[:8]} {etich}: NON TROVATO")
            problemi.append(f"{etich}: sha256 non trovato")
            continue
        for nome, pa in trovati:
            dove = []
            if any(r.split("  ", 1) == [h, pa] for r in righe(d / f"{nome}.copy.sha256")):
                dove.append("copiato in archivio")
            for x in (r.split("  ") for r in righe(d / f"{nome}.twins")):
                if x[0] == h and x[1] == pa:
                    dove.append(f"gemello gia' su WORK: {x[2]}")
            for x in (r.split("  ") for r in righe(d / f"{nome}.doppi")):
                if x[0] == h and x[1] == pa:
                    dove.append(f"doppio di {x[2]}, copiato (controllato nei manifest della copia)")
            out_r.append(f"{h[:8]} {etich}: voce {nome} (attesa {attesa}{'' if nome == attesa else ': DIVERSA'}), {pa}: {'; '.join(dove)}")
            if nome != attesa:
                problemi.append(f"{etich}: in una voce diversa dall'attesa")
    out_r.append(f"PROBLEMI: {len(problemi)}")
    out_r += problemi
    out.write_text("\n".join(out_r) + "\n", encoding="utf-8")
    print("\n".join(out_r[-12:]))


if __name__ == "__main__":
    main()
