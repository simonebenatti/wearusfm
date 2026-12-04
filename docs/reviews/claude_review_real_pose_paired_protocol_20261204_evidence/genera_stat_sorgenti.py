"""Genera lo script (solo libreria standard) che su Leonardo, in sola lettura, controlla:

1. il checkpoint del FM nominato dalla ricevuta di estrazione (byte e SHA-256);
2. i 9.750 file sorgente elencati in `raw_inputs.file_states` della stessa ricevuta: presenza, byte, inode e data rispetto alla ricevuta.

Nessuna scrittura sul cluster: solo `os.stat` e una lettura del checkpoint per l'impronta.

Uso, dalla radice del worktree:
    python genera_stat_sorgenti.py <file di uscita per lo script remoto, fuori dal repository>
    ssh -o BatchMode=yes leonardo python3 - < <script remoto> > sorgenti_scratch_20261204.txt
"""
import json
import subprocess
import sys

RECEIPT = "2930d7d6:results/infra/consolidation_long_20261105/execution/receipts/LONG-G49046-pose-val-20261105.json"


def find(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            yield from find(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from find(v, key)


doc = json.loads(subprocess.run(["git", "show", RECEIPT], capture_output=True, check=True).stdout)
states = next(v for v in find(doc, "file_states") if isinstance(v, dict))
items = sorted((path, int(s["bytes"]), int(s["inode"]), int(s["mtime_ns"])) for path, s in states.items())
assert len(items) == 9750, len(items)
ckpt = next(v for v in find(doc, "checkpoint") if isinstance(v, str))
ckpt_sha = next(v for v in find(doc, "checkpoint_sha256") if isinstance(v, str))

REMOTE = r'''
import collections
import hashlib
import os
import time

ITEMS = __ITEMS__
CKPT, CKPT_SHA = __CKPT__, __CKPT_SHA__

print("# Lettura in sola lettura su Leonardo (login):", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
print("## checkpoint del FM nominato dalla ricevuta LONG-G49046-pose-val-20261105.json")
print(CKPT)
try:
    st = os.stat(CKPT)
    h = hashlib.sha256()
    with open(CKPT, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    print("byte:", st.st_size, "| data:", time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)))
    print("sha256:", h.hexdigest())
    print("uguale a checkpoint_sha256 della ricevuta:", h.hexdigest() == CKPT_SHA)
except OSError as exc:
    print("non leggibile:", exc)

print("## i file sorgente elencati in raw_inputs.file_states della stessa ricevuta (solo os.stat)")
present = missing = same_bytes = same_inode = same_mtime = 0
roots, days_now, days_receipt = collections.Counter(), collections.Counter(), collections.Counter()
names = collections.Counter()
miss, diff = [], []
t0 = time.time()
for path, nbytes, inode, mtime_ns in ITEMS:
    days_receipt[time.strftime("%Y-%m-%d", time.localtime(mtime_ns / 1e9))] += 1
    try:
        st = os.stat(path)
    except OSError:
        missing += 1
        if len(miss) < 10:
            miss.append(path)
        continue
    present += 1
    roots["/".join(path.split("/")[:8])] += 1
    names[os.path.basename(path)] += 1
    if st.st_size == nbytes:
        same_bytes += 1
    elif len(diff) < 10:
        diff.append((path, nbytes, st.st_size))
    same_inode += st.st_ino == inode
    same_mtime += st.st_mtime_ns == mtime_ns
    days_now[time.strftime("%Y-%m-%d", time.localtime(st.st_mtime))] += 1
print("voci nella ricevuta:", len(ITEMS), "| presenti oggi:", present, "| mancanti:", missing)
print("presenti per radice:", sorted(roots.items()))
print("presenti per nome di file:", sorted(names.items()))
print("byte uguali alla ricevuta:", same_bytes, "su", present)
print("inode uguale alla ricevuta:", same_inode, "su", present)
print("data di modifica uguale alla ricevuta (al nanosecondo):", same_mtime, "su", present)
print("giorni di modifica nella ricevuta:", sorted(days_receipt.items()))
print("giorni di modifica oggi:", sorted(days_now.items()))
print("primi mancanti:", miss)
print("primi con byte diversi (percorso, ricevuta, oggi):", diff)
print("secondi per gli stat:", round(time.time() - t0, 1))
'''

out = REMOTE.replace("__ITEMS__", repr(items)).replace("__CKPT_SHA__", repr(ckpt_sha)).replace("__CKPT__", repr(ckpt))
with open(sys.argv[1], "w") as fh:
    fh.write(out)
print("script remoto scritto:", sys.argv[1], "| voci:", len(items), "| checkpoint:", ckpt)
