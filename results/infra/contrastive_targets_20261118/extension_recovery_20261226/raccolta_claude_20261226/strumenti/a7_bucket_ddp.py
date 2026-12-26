# Dimensione dei gruppi DDP per rango. Argomento: cartella con ddp_layout.step0019619.rank{0..3}.json
# (copie del job 110748, con lo stesso SHA-256 della ricevuta; stanno nell'archivio su WORK).
import json
import sys
for r in range(4):
    d = json.load(open(f"{sys.argv[1]}/ddp_layout.step0019619.rank{r}.json")); s = [sum(m["numel"] for m in b["members"]) for b in d["layout"]]
    print("rango", r, "gruppi", len(s), "elementi", s, "posizione di 7.099.776:", s.index(7099776) + 1)
