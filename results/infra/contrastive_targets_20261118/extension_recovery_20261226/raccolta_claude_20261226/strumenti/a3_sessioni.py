# 1) presenza per nome di ogni sessione idonea, con la priorita' delle radici del loader (WORK, poi SCRATCH), e dei file di posa
# 2) ultimo accesso noto dei file di emg2pose: censimento del 16/12 sera, aggiornato al 17/12 per le sessioni lette dal 110748
import csv, gzip, json
from collections import Counter, defaultdict
from datetime import date, timedelta
D = "/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/"
CENS = "/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/letture_accessi_emg2pose_sera.txt"
m = json.loads(gzip.open(D + "manifest_v1_1_nested_1.json.gz", "rb").read()); c = {k: i for i, k in enumerate(m["columns"])}
rows = [r for r in m["rows"] if r[c["split"]] == "pretraining"]
key = lambda r: "%s/%s/%s" % (r[c["dataset"]], r[c["subject"]], r[c["session"]])
orig = json.load(open(D + "file_c0_39237/runs/origin_sessions.json"))
assert orig == [key(r) for r in rows], "origin_sessions.json diverso dall'ordine del manifest"
names = lambda f: {l.strip()[2:] if l.startswith("./") else l.strip() for l in gzip.open(D + "nomi/" + f, "rt")}
work = names("work.gz"); scr = names("scratch_emg2pose.gz") | names("scratch_altri.gz"); pose = names("scratch_emg2pose_pose.gz")
elig = [r for r in rows if r[c["weight"]] > 0]
root, missing, npose = defaultdict(Counter), [], 0
folder = {}
for r in elig:
    base = "%s/%s" % (r[c["dataset"]], r[c["subject"]]); s = r[c["session"]]
    cands = [base + "/" + s, base] if s == "s" else [base + "/" + s]
    hit = next(((n, d) for n, tree in (("WORK", work), ("SCRATCH", scr)) for d in cands if d + "/metadata.json" in tree), None)
    if hit is None: missing.append(key(r) + " metadata.json"); continue
    tree = work if hit[0] == "WORK" else scr
    if hit[1] + "/data_int16.npy" not in tree: missing.append(hit[1] + "/data_int16.npy")
    root[r[c["dataset"]]][hit[0]] += 1; folder[key(r)] = hit
    if r[c["dataset"]] == "emg2pose":
        npose += 1
        for f in ("pose_200hz_f16.npy", "pose_valid.npy"):
            q = "emg2pose_pose/%s/%s/%s" % (r[c["subject"]], s, f)
            if q not in pose: missing.append(q)
print("righe pretraining", len(rows), "idonee (peso > 0)", len(elig), "di posa", npose, "mancanti per nome", len(missing), missing[:3])
for d in sorted(root): print("  ", d, dict(root[d]))
print("totale per radice", dict(sum((Counter(v) for v in root.values()), Counter())))
# ultimo accesso
acc = {"emg2pose": {}, "emg2pose_pose": {}}; sec = None
for l in open(CENS, encoding="utf-8", errors="replace"):
    if l.startswith("## emg2pose_pose: tutti"): sec = "emg2pose_pose"; continue
    if l.startswith("## emg2pose: tutti"): sec = "emg2pose"; continue
    if l.startswith("#"): continue
    b, day, path = l.rstrip("\n").split("\t"); acc[sec][path] = day
letti = set()
for l in gzip.open(D + "origine_19619_33416.tsv.gz", "rt"): letti.update(int(x) for x in l.split("\t")[1].split())
lk = {orig[i] for i in letti}
print("sessioni diverse lette dal 110748 (19.619-33.416):", len(lk), "di cui emg2pose", sum(k.startswith("emg2pose/") for k in lk), "| non idonee:", len(lk - {key(r) for r in elig}))
old = Counter(); oldD = Counter(); oldP = Counter(); nocens = 0; byt = 0
for r in elig:
    if r[c["dataset"]] != "emg2pose": continue
    p = "%s/%s" % (r[c["subject"]], r[c["session"]])
    try:
        a = acc["emg2pose"][p + "/data_int16.npy"]; b = min(acc["emg2pose_pose"][p + "/" + f] for f in ("pose_200hz_f16.npy", "pose_valid.npy"))
    except KeyError: nocens += 1; continue
    if key(r) in lk: a = max(a, "2026-12-17"); b = max(b, "2026-12-17")
    oldD[a] += 1; oldP[b] += 1; old[min(a, b)] += 1
print("emg2pose idonee senza riga nel censimento:", nocens)
print("ultimo accesso piu' vecchio fra i file che servono -> sessioni | supera i 40 giorni dal"); tot = 0
for d in sorted(old):
    tot += old[d]; print("  ", d, old[d], "| dal", (date.fromisoformat(d) + timedelta(days=40)).strftime("%d/%m/%Y"), "| cumulate", tot, "| solo dati", oldD[d], "| solo posa", oldP[d])
json.dump({"idonee": len(elig), "posa": npose, "mancanti_per_nome": missing, "radici": {k: dict(v) for k, v in root.items()}, "ultimo_accesso_emg2pose_idonee": dict(sorted(old.items())), "sessioni_lette_110748": len(lk)}, open(D + "sessioni_e_accessi.json", "w"), indent=1)
# 3) dataset nei batch dei passi con attesa lunga
t = {int(r["step"]): float(r["t_data_s"]) for r in csv.DictReader(open(D + "tempi_c0_39237.tsv"), delimiter="\t")}
ds = [k.split("/")[0] for k in orig]; have, longh, nl, n = Counter(), Counter(), 0, 0
for l in gzip.open(D + "origine_19619_33416.tsv.gz", "rt"):
    s, o = l.split("\t"); s = int(s); L = t[s] > 10; n += 1; nl += L
    for d in {ds[int(x)] for x in o.split()}:
        have[d] += 1; longh[d] += L
print("passi", n, "con attesa > 10 s", nl, "(%.1f%%)" % (100 * nl / n), "| per dataset: passi che lo contengono, quota con attesa > 10 s con / senza")
for d in sorted(have, key=lambda d: -(longh[d] / have[d])): print("   %-13s %6d  %5.1f%% / %5.1f%%  %s" % (d, have[d], 100 * longh[d] / have[d], 100 * (nl - longh[d]) / max(1, n - have[d]), dict(root[d])))
