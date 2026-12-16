#!/usr/bin/env python3
"""Sessioni del manifest per dataset e split (solo conteggi). Uso: split_per_dataset.py <manifest.json.gz>"""
import collections
import gzip
import json
import sys

m = json.load(gzip.open(sys.argv[1], "rt", encoding="utf-8"))
ic = {c: i for i, c in enumerate(m["columns"])}
c = collections.Counter()
for r in m["rows"]:
    sp = r[ic["split"]]
    if sp == "pretraining" and not r[ic["weight"]]:
        sp = "pretraining (peso 0)"
    c[(r[ic["dataset"]], sp)] += 1
for k in sorted(c):
    print(f"{k[0]:<16}{k[1]:<24}{c[k]:>7}")
