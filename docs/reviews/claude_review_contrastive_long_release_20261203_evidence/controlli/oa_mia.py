"""O-A: modello vero dei tre bracci (270 parametri?), poi il lettore vero verify_layout su ricevute
costruite dal raggruppamento storico, e sue alterazioni. Sola lettura sul clone."""
import copy, hashlib, json, os, runpy, shutil, sys, tempfile
from pathlib import Path

CLONE = Path(sys.argv[1])
sys.path.insert(0, str(CLONE / "scripts")); sys.path.insert(0, str(CLONE / "src"))
import torch
from contrastive_prepare import config_from_dict
from wearusfm.model.fm import WearUsFM
from wearusfm.training import run as T
from wearusfm.training import ddp_layout as L
from wearusfm.training.contrastive_objectives import attach_contrastive_head

AREA = CLONE / "results/infra/contrastive_targets_20261118"
B = AREA / "benchmark_execution_20261121"
files = runpy.run_path(str(AREA / "training_proposal_20261202/prepare_recipes.py"))["candidate_files"]()
named = {}
for arm in ("C0", "CN", "CR"):
    cfg = config_from_dict(json.loads(files[f"{arm}.5000.config.json"]))
    torch.manual_seed(0)
    student = WearUsFM(cfg.model)
    attach_contrastive_head(student)
    grad = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    ddp_order = [p for m in T._Objective(student).modules() for p in m.parameters(recurse=False) if p.requires_grad]
    named[arm] = [(n, p.numel(), str(p.dtype), p.element_size()) for n, p in grad]
    print(f"{arm}: parametri con gradiente {len(grad)} su {sum(1 for _ in student.parameters())}; elementi {sum(p.numel() for _, p in grad)};"
          f" ordine DDP = ordine dei nomi: {[id(p) for _, p in grad] == [id(p) for p in ddp_order]}; ultimi quattro: {[n for n, _ in grad[-4:]]}")
    del student
print("stessi nomi, forme e tipi nei tre bracci:", named["C0"] == named["CN"] == named["CR"])
print("tipi presenti:", sorted({d for _, _, d, _ in named["CN"]}), "| parametri float64:", [(i, n, k) for i, (n, k, d, _) in enumerate(named["CN"]) if d == "torch.float64"][:6])

def historical(arm, rank=0):
    row = json.loads((B / arm / f"trace-{rank}.ddp.jsonl").read_bytes().splitlines()[0])
    ids = [[int(i) for i in b.split()] for b in row["rebuilt_per_bucket_param_indices"].split(",")]
    return ids, [int(n) for n in row["rebuilt_bucket_sizes"].split(",")]

ids, sizes = historical("CN")
print("storico CN: gruppi", len(ids), "parametri", sum(map(len, ids)), "byte", sizes, "| CR identico:", historical("CR") == (ids, sizes),
      "| quattro rank identici:", all(historical(a, r) == (ids, sizes) for a in ("CN", "CR") for r in range(4)))

def layout_from(ids, params):
    layout = []
    for index, bucket in enumerate(ids):
        offset, members = 0, []
        dtypes = {params[i][2] for i in bucket}
        assert len(dtypes) == 1, dtypes
        for i in bucket:
            members.append({"id": i, "name": params[i][0], "offset": offset, "numel": params[i][1]})
            offset += params[i][1]
        layout.append({"index": index, "dtype": dtypes.pop(), "bytes": offset * params[bucket[0]][3], "members": members})
    return layout

base = layout_from(ids, named["CN"])
print("byte dei gruppi ricostruiti dal modello vero = byte storici:", [b["bytes"] for b in base] == sizes)

def receipts(folder, arm, layouts):  # layouts: {(update, rank): layout}
    for (update, rank), layout in layouts.items():
        rec = {"schema": L.SCHEMA, "arm": arm, "rank": rank, "world_size": 4, "update": update,
               "phase": "initial" if update == 5000 else "resume", "host": "prova", "device": "cuda:0",
               "layout_sha256": L._layout_sha(layout), "layout": layout}
        L._path(folder, update, rank).write_text(json.dumps(rec, indent=2) + "\n")

def attempt(label, arm, endpoint, layouts, post=None, bench=None):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"; out.mkdir()
        receipts(out, arm, layouts)
        if post: post(out)
        try:
            res = L.verify_layout(out, arm, endpoint, benchmark_dir=bench or (B / arm))
            print(f"ACCETTATO  {label}: {{k: res[k] for k in ('updates','ranks','parameters','buckets','historical_layout')}}".replace("{k: res[k] for k in ('updates','ranks','parameters','buckets','historical_layout')}", str({k: res[k] for k in ("updates", "ranks", "parameters", "buckets", "historical_layout")})))
        except Exception as exc:
            print(f"RIFIUTATO  {label}: {type(exc).__name__}: {str(exc)[:120]}")

full = lambda lay, updates: {(u, r): lay for u in updates for r in range(4)}
for arm in ("C0", "CN", "CR"):
    attempt(f"{arm}-5000, quattro ricevute col raggruppamento storico", arm, 5000, full(base, [5000]))
    attempt(f"{arm}-19618, ricevute a 5.000 e 5.001 uguali", arm, 19618, full(base, [5000, 5001]))

def swapped_members(lay):
    lay = copy.deepcopy(lay); m = lay[1]["members"]; m[0], m[1] = m[1], m[0]
    off = 0
    for row in m: row["offset"] = off; off += row["numel"]
    return lay
alt = swapped_members(base)
x = full(base, [5000]); x[(5000, 2)] = alt
attempt("CN-5000, il rank 2 ha due parametri scambiati in un gruppo", "CN", 5000, x)
attempt("CN-5000, tutti i rank con due parametri scambiati (diverso dallo storico)", "CN", 5000, full(alt, [5000]))
attempt("C0-5000, tutti i rank con due parametri scambiati (C0 non ha riferimento storico)", "C0", 5000, full(alt, [5000]))
x = full(base, [5000, 5001]); 
for r in range(4): x[(5001, r)] = alt
attempt("CR-19618, i gruppi a 5.001 differiscono da quelli a 5.000", "CR", 19618, x)
attempt("C0-19618, i gruppi a 5.001 differiscono da quelli a 5.000", "C0", 19618, x)
x = full(base, [5000]); del x[(5000, 3)]
attempt("CN-5000, manca la ricevuta del rank 3", "CN", 5000, x)
attempt("CN-19618, mancano le ricevute a 5.001", "CN", 19618, full(base, [5000]))
short = copy.deepcopy(base); gone = short[-1]["members"].pop(); short[-1]["bytes"] -= gone["numel"] * 4
attempt("C0-5000, 269 parametri su tutti i rank", "C0", 5000, full(short, [5000]))
dup = copy.deepcopy(base); dup[-1]["members"][-1]["id"] = dup[-1]["members"][0]["id"]
attempt("C0-5000, un identificativo ripetuto", "C0", 5000, full(dup, [5000]))
over = copy.deepcopy(base); over[2]["members"][1]["offset"] -= 1
attempt("C0-5000, due parametri sovrapposti nel gruppo", "C0", 5000, full(over, [5000]))
def bad_sha(out):
    p = L._path(out, 5000, 1); rec = json.loads(p.read_text()); rec["layout_sha256"] = "0" * 64; p.write_text(json.dumps(rec))
attempt("CN-5000, impronta del layout non coerente sul rank 1", "CN", 5000, full(base, [5000]), post=bad_sha)
def wrong_phase(out):
    p = L._path(out, 5001, 0); rec = json.loads(p.read_text()); rec["phase"] = "initial"; p.write_text(json.dumps(rec))
attempt("CN-19618, ricevuta a 5.001 marcata come fase iniziale", "CN", 19618, full(base, [5000, 5001]), post=wrong_phase)
def wrong_arm(out):
    p = L._path(out, 5000, 0); rec = json.loads(p.read_text()); rec["arm"] = "CR"; p.write_text(json.dumps(rec))
attempt("CN-5000, ricevuta di un altro braccio", "CN", 5000, full(base, [5000]), post=wrong_arm)
def linked(out):
    p = L._path(out, 5000, 0); q = out / "vera.json"; p.rename(q); p.symlink_to(q)
attempt("CN-5000, ricevuta sostituita da un link", "CN", 5000, full(base, [5000]), post=linked)
with tempfile.TemporaryDirectory() as tmp:
    fake = Path(tmp) / "CN"; shutil.copytree(B / "CN", fake)
    p = fake / "trace-2.ddp.jsonl"; p.write_bytes(p.read_bytes().replace(b"268 269", b"269 268", 1))
    attempt("CN-5000, traccia storica del rank 2 alterata", "CN", 5000, full(base, [5000]), bench=fake)
