#!/usr/bin/env python3
"""Prova di rilettura_20261229.py: la sua uscita sulle due letture precedenti (26/12 e 27/12) deve dare gli stessi conteggi gia'
pubblicati in ../c1c2_20261227/date_accesso_c12_20261227.txt, scritti da un altro strumento (date_accesso_c12.py).
Confronta quattro parti e stampa per ciascuna «UGUALE» oppure «DIVERSO», con il numero di elementi confrontati.
Uso: python3 -I prova_strumento_20261229.py <uscita del nuovo strumento sulle letture del 26 e del 27/12> <uscita pubblicata>
"""
import re
import sys

nuovo = open(sys.argv[1], encoding="utf-8").read().split("\n")
pub = open(sys.argv[2], encoding="utf-8").read().split("\n")
esito = []


def sezione(righe, inizio, fine):
    out, dentro = [], False
    for r in righe:
        if r.startswith(inizio):
            dentro = True
            continue
        if dentro and r.startswith("== ") and (fine is None or r.startswith(fine) or True):
            break
        if dentro:
            out.append(r)
    return out


# 1. righe per cartella, tipo e split con tutte le date
gruppo = re.compile(r"^emg2pose(_pose)? +(EMG|posa|altri file) ")
a = [r for r in nuovo if gruppo.match(r)]
b = [r for r in pub if gruppo.match(r)]
esito.append(("date per cartella, tipo e split (sezione 2 del nuovo, sezione 1 del pubblicato)", a == b, len(a), len(b)))

# 2. calendario degli array: (split, data) -> numero
cal_n, sp = {}, None
for r in sezione(nuovo, "== 4.", None):
    m = re.match(r"^(pretraining \(peso 0\)|pretraining|test): array (\d+)", r)
    if m:
        sp = m.group(1)
        continue
    m = re.match(r"^  ultimo accesso (\S+): (\d+) array", r)
    if m and sp:
        cal_n[(sp, m.group(1))] = int(m.group(2))
cal_p = {}
for r in sezione(pub, "== 5.", None):
    m = re.match(r"^(pretraining \(peso 0\)|pretraining|test): array (\d+); (.*)$", r)
    if m:
        for d, n in re.findall(r"(\d{4}-\d{2}-\d{2}): (\d+) \(40 giorni", m.group(3)):
            cal_p[(m.group(1), d)] = int(n)
esito.append(("calendario degli array per split e data (sezione 4 del nuovo, sezione 5 del pubblicato)", cal_n == cal_p, len(cal_n), len(cal_p)))

# 3. file spariti, nuovi, con byte diversi, per cartella
def terne(righe, inizio):
    out = {}
    for r in sezione(righe, inizio, None):
        m = re.match(r"^(emg2pose(?:_pose)?): .*spariti (\d+), nuovi (\d+), con byte diversi (\d+)", r)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return out


t_n, t_p = terne(nuovo, "== 1."), terne(pub, "== 4.")
esito.append(("spariti, nuovi, byte diversi per cartella (sezione 1 del nuovo, sezione 4 del pubblicato)", t_n == t_p and len(t_n) == 2, len(t_n), len(t_p)))

# 4. file dei due elenchi congelati
def elenchi(righe, inizio):
    out = {}
    for r in sezione(righe, inizio, None):
        m = re.match(r"^(emg2pose(?:_pose)?): righe dell'elenco (\d+), nella lettura (\d+), assenti (\d+); date: (.*)$", r)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5))
    return out


e_n, e_p = elenchi(nuovo, "== 6."), elenchi(pub, "== 2.")
esito.append(("file dei due elenchi congelati (sezione 6 del nuovo, sezione 2 del pubblicato)", e_n == e_p and len(e_n) == 2, len(e_n), len(e_p)))

print("# prova_strumento_20261229.py: rilettura_20261229.py sulle letture del 26/12 e del 27/12, contro i conteggi pubblicati il 27/12")
for titolo, uguale, na, nb in esito:
    print(f"{'UGUALE' if uguale else 'DIVERSO'}: {titolo}; elementi {na} e {nb}")
sys.exit(0 if all(u for _, u, _, _ in esito) else 1)
