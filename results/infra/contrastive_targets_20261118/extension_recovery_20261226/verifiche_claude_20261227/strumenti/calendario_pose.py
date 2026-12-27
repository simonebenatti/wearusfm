"""Ultimo accesso dei file di emg2pose usati da C0 dopo le copie dello storage. Argomenti: file gzip, prefisso (emg2pose o emg2pose_pose)."""
import sys, zlib, json, collections, datetime as DT
sys.path[:0] = ["src", "scripts"]
from pathlib import Path
from release import contrastive_extension_jobs as jobs
from wearusfm.training.run import load_index
from wearusfm.data import pose_targets as PT
h = json.load(open("results/infra/contrastive_targets_20261118/releases/benchmark_20261121/benchmark_C0.job.json"))
cfg = jobs.recipe("C0", 39237)
idx = load_index(Path("/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/manifest_v1_1_nested_1.json.gz"), [Path(p) for p in h["roots"]], cfg["datasets"], cfg["nested"])
rows = [r for r, w in zip(idx.rows, idx.weights, strict=True) if w > 0 and r["dataset"] == "emg2pose"]
raw = open(sys.argv[1], "rb").read(); raw = raw[raw.index(b"\x1f\x8b"):]
f = {}
for l in zlib.decompressobj(31).decompress(raw).decode().splitlines():
    p = l.split("|")
    if len(p) == 3: f[p[2]] = (float(p[0]), int(p[1]))
print("file letti", len(f), "| sessioni di posa di C0", len(rows))
bad = collections.Counter(); acc = collections.defaultdict(collections.Counter); primo = {}
for r in rows:
    s = f"{r['subject']}/{r['session']}"; n = r["n_samples"] // PT.BLOCK
    if sys.argv[2] == "emg2pose":
        att = {f"{s}/data_int16.npy": 128 + 2 * r["n_samples"] * r["n_channels"], f"{s}/metadata.json": None}
    else:
        q = PT.pose_dir(Path("X"), Path("R/emg2pose") / s).relative_to("X").as_posix()
        att = {f"{q}/{PT.POSE_FILE}": 128 + 2 * n * PT.N_JOINTS, f"{q}/{PT.VALID_FILE}": 128 + n, f"{q}/{PT.META_FILE}": None}
    for k, e in att.items():
        t = k.rsplit("/", 1)[-1]
        if k not in f: bad["manca " + t] += 1; continue
        a, b = f[k]
        if e is not None and b != e: bad["byte diversi " + t] += 1
        acc[t][DT.datetime.fromtimestamp(a).strftime("%Y-%m-%d")] += 1; primo[t] = min(primo.get(t, 9e18), a)
print("discordanze:", dict(bad) or "nessuna")
for t in acc: print(t, dict(sorted(acc[t].items())), "| 40 giorni dal", (DT.datetime.fromtimestamp(primo[t]) + DT.timedelta(40)).strftime("%d/%m/%Y %H:%M:%S"))
