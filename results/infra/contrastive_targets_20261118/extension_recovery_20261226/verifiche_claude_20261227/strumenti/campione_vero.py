"""Prepara uno script autonomo con il CODICE di GPT (_array, _inspect) e 3 sessioni per dataset, lette gia' il 26 o 27/12: le date non cambiano in modo utile."""
import sys, json, zlib, base64, inspect, datetime as DT, collections
sys.path[:0] = ["src", "scripts"]
from pathlib import Path
from release import contrastive_extension_jobs as jobs, contrastive_c0_inputs as I
from wearusfm.training.run import load_index
from wearusfm.data import pose_targets as PT
D = "/Users/simonebenatti/wearusfm_local/review_c0_recovery_20261227/"
h = json.load(open("results/infra/contrastive_targets_20261118/releases/benchmark_20261121/benchmark_C0.job.json")); cfg = jobs.recipe("C0", 39237)
idx = load_index(Path("/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/manifest_v1_1_nested_1.json.gz"), [Path(p) for p in h["roots"]], cfg["datasets"], cfg["nested"])
rows = [r for r, w in zip(idx.rows, idx.weights, strict=True) if w > 0]
def leggi(n):
    r = open(D + n, "rb").read(); return zlib.decompressobj(31).decompress(r[r.index(b"\x1f\x8b"):]).decode().splitlines()
soglia = DT.datetime(2026, 12, 26).timestamp()
pose = {l.split("|")[2].rsplit("/", 1)[0] for l in leggi("pose_ora.raw") if l.count("|") == 2 and l.endswith("pose_200hz_f16.npy") and float(l.split("|")[0]) >= soglia}
emg = {l.split("|")[2].rsplit("/", 1)[0] for l in leggi("emg_ora.raw") if l.count("|") == 2 and l.endswith("data_int16.npy") and float(l.split("|")[0]) >= soglia}
sel = collections.defaultdict(list)
for r in rows:
    if len(sel[r["dataset"]]) >= 3: continue
    if r["dataset"] == "emg2pose" and not (f"{r['subject']}/{r['session']}" in emg and PT.pose_dir(Path("X"), Path("R/emg2pose") / r["subject"] / r["session"]).relative_to("X").as_posix() in pose): continue
    sel[r["dataset"]].append({k: r[k] for k in ("dataset", "subject", "session", "n_samples", "n_channels", "n_segments", "sidecar_sha256")})
dati = base64.b64encode(zlib.compress(json.dumps({"rows": sum(sel.values(), []), "roots": h["roots"], "pose": cfg["loader"]["pose_root"]}).encode())).decode()
src = "\n".join(["import hashlib, json, math, os, stat, time, zlib, base64, collections", "from pathlib import Path", "import numpy as np", f"CHUNK = {I.CHUNK}",
  "class PT:", f"    BLOCK, N_JOINTS, NATIVE_FS_HZ = {PT.BLOCK}, {PT.N_JOINTS}, {PT.NATIVE_FS_HZ}", f"    POSE_FILE, VALID_FILE = {PT.POSE_FILE!r}, {PT.VALID_FILE!r}",
  "    class PoseStore:", "        applies = staticmethod(lambda row: row['dataset'] == 'emg2pose')", "    pose_dir = None",
  inspect.getsource(PT.pose_dir), "PT.pose_dir = staticmethod(pose_dir)", *(inspect.getsource(getattr(I, n)) for n in ("_probe", "_nonblocking", "_array", "_inspect")),
  f"X = json.loads(zlib.decompress(base64.b64decode('{dati}')))", """
class Index:
    def path_of(self, row):
        for root in X['roots']:
            base = Path(root) / row['dataset'] / row['subject']
            for c in ((base / row['session'], base) if row['session'] == 's' else (base / row['session'],)):
                if (c / 'metadata.json').exists(): return c
        raise FileNotFoundError('sessione assente')
t0 = time.time(); ok = collections.Counter(); ko = []; ver = collections.Counter(); forme = {}; sh = collections.Counter()
for r in X['rows']:
    try:
        folder, heads, _ = _inspect(Index(), r, Path(X['pose']), False)
        ok[r['dataset']] += 1; forme[r['dataset']] = len(heads[0]['shape'])
        for x in heads: ver[(x['name'], x['dtype'], tuple(x['version']), x['offset'], x['fortran'])] += 1
    except Exception as e: ko.append((r['dataset'], type(e).__name__, str(e).rsplit(': ', 1)[-1][:120]))
print('sessioni accettate', sum(ok.values()), 'su', len(X['rows']), dict(ok)); print('respinte', ko or 'nessuna'); print('assi degli array EMG', forme); print('intestazioni', dict(ver)); print('secondi', round(time.time() - t0, 1))"""])
open(D + "campione_remoto.py", "w").write(src); compile(src, "x", "exec"); print("sessioni scelte:", {k: len(v) for k, v in sel.items()}, "| byte dello script", len(src))
