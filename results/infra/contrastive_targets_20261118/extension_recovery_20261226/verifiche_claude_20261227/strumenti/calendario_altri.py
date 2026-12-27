"""Ultimo accesso dei file degli altri 16 dataset usati da C0, con la stessa priorita' delle radici del loader."""
import sys, json, collections, datetime as DT
sys.path[:0] = ["src", "scripts"]
from pathlib import Path
from release import contrastive_extension_jobs as jobs
from wearusfm.training.run import load_index
h = json.load(open("results/infra/contrastive_targets_20261118/releases/benchmark_20261121/benchmark_C0.job.json"))
print("radici:", [("WORK" if "leonardo_work" in r else "SCRATCH") for r in h["roots"]])
cfg = jobs.recipe("C0", 39237)
idx = load_index(Path("/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/manifest_v1_1_nested_1.json.gz"), [Path(p) for p in h["roots"]], cfg["datasets"], cfg["nested"])
rows = [r for r, w in zip(idx.rows, idx.weights, strict=True) if w > 0 and r["dataset"] != "emg2pose"]
f = {}
for l in open("/Users/simonebenatti/wearusfm_local/review_c0_recovery_20261227/accessi_altri.txt"):
    p = l.rstrip("\n").split("|")
    if len(p) != 3: continue
    radice = "W" if p[0].startswith("W") else "S"
    try: a = float(p[0].lstrip("W"))
    except ValueError: continue
    f[(radice, p[2])] = (a, int(p[1]))
print("file letti:", collections.Counter(k[0] for k in f))
bad = collections.Counter(); acc = collections.defaultdict(collections.Counter); primo = {}
for r in rows:
    base = f"{r['dataset']}/{r['subject']}"
    cand = [f"{base}/{r['session']}", base] if r["session"] == "s" else [f"{base}/{r['session']}"]
    d = next(((q, c) for q in "WS" for c in cand if (q, f"{c}/metadata.json") in f), None)
    if d is None: bad[f"{r['dataset']}: sessione assente"] += 1; continue
    for n in ("data_int16.npy", "metadata.json"):
        k = (d[0], f"{d[1]}/{n}")
        if k not in f: bad[f"{r['dataset']}: manca {n}"] += 1; continue
        a, b = f[k]
        if n == "data_int16.npy":
            att = 2 * r["n_samples"] * r["n_channels"]
            if b - att not in (128,): bad[f"{r['dataset']}: byte {b - att}"] += 1
        if d[0] == "S":
            acc[(r["dataset"], n)][DT.datetime.fromtimestamp(a).strftime("%Y-%m-%d")] += 1
            primo[(r["dataset"], n)] = min(primo.get((r["dataset"], n), 9e18), a)
print("sessioni:", len(rows), "| discordanze:", dict(bad) or "nessuna")
for k in sorted(acc): print(k, dict(sorted(acc[k].items())), "| 40 giorni dal", (DT.datetime.fromtimestamp(primo[k]) + DT.timedelta(40)).strftime("%d/%m/%Y %H:%M"))
