"""Sola lettura, sul nodo di login di Leonardo: metadati per finestra della cache di validazione del FM (`meta_json` dentro `val.npz`).

Solo libreria standard (python3 di sistema). Legge un unico membro dell'archivio (circa 21 MB), nessun array numerico. Non scrive nulla.
Uso dal Mac:  ssh leonardo python3 - < leggi_meta_cache.py
"""
import collections
import json
import struct
import zipfile

PATH = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/consolidation_long_20261105/49046/pose/val/val.npz"

with zipfile.ZipFile(PATH) as z:
    names = z.namelist()
    with z.open("meta_json.npy") as f:
        raw = f.read()
assert raw[:6] == b"\x93NUMPY", raw[:6]
major = raw[6]
if major == 1:
    hlen = struct.unpack("<H", raw[8:10])[0]
    off = 10 + hlen
else:
    hlen = struct.unpack("<I", raw[8:12])[0]
    off = 12 + hlen
header = raw[10 if major == 1 else 12:off].decode("latin1").strip()
meta = json.loads(raw[off:].decode("utf-32-le").rstrip("\x00"))

print("file:", PATH)
print("membri dell'archivio:", sorted(names))
print("intestazione di meta_json.npy:", header)
print("finestre:", len(meta))
print("chiavi per finestra:", sorted(meta[0]))
users = sorted({m["user"] for m in meta})
print("utenti distinti:", len(users), users)
recs = {(m["user"], m["stem"]) for m in meta}
print("registrazioni distinte (utente, stem):", len(recs))
print("indici `recording` distinti:", len({m["recording"] for m in meta}))
keys = collections.Counter((m["user"], m["stem"], m["start"]) for m in meta)
print("chiavi (utente, stem, start) distinte:", len(keys), "| ripetute:", sum(1 for v in keys.values() if v > 1))
print("fs distinti:", sorted({m["fs"] for m in meta}), "| n_patches distinti:", sorted({m["n_patches"] for m in meta}))
starts = [int(m["start"]) for m in meta]
print("start minimo e massimo (campioni):", min(starts), max(starts))
for mod in (10, 50, 400, 8000):
    c = collections.Counter(s % mod for s in starts)
    nz = sum(v for k, v in c.items() if k != 0)
    print("start non multipli di %d: %d su %d" % (mod, nz, len(starts)), "| resti distinti:", len(c))
per_rec = collections.Counter((m["user"], m["stem"]) for m in meta)
print("finestre per registrazione (valore: quante registrazioni):", sorted(collections.Counter(per_rec.values()).items()))
print("finestre per utente:", sorted(collections.Counter(m["user"] for m in meta).items()))
print("lati:", sorted(collections.Counter(m["side"] for m in meta).items()))
print("stem che finiscono con il lato dichiarato:", sum(1 for m in meta if str(m["stem"]).endswith("_" + str(m["side"]))), "su", len(meta))
print("fasi distinte:", len({m["stage"] for m in meta}), "| sessioni distinte:", len({(m["user"], m["session"]) for m in meta}))
# Ordine delle righe: come l'estrattore (utente, sessione, stem), finestre in ordine di start dentro la registrazione?
order = [(m["user"], m["session"], m["stem"], int(m["start"])) for m in meta]
print("righe in ordine (utente, sessione, stem, start) crescente:", order == sorted(order))
print("indice `recording` non decrescente lungo le righe:", all(a["recording"] <= b["recording"] for a, b in zip(meta, meta[1:])))
# Sovrapposizioni fra finestre della stessa registrazione (4 s = 8000 campioni)
by = collections.defaultdict(list)
for m in meta:
    by[(m["user"], m["stem"])].append(int(m["start"]))
overlap = sum(1 for v in by.values() for a, b in zip(sorted(v), sorted(v)[1:]) if b - a < 8000)
print("coppie di finestre consecutive della stessa registrazione che si sovrappongono:", overlap)
