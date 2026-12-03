"""O-C e O-A sulle ricevute scritte dal TRAINER VERO (test Gloo di GPT, 4 processi CPU, modello piccolo,
ripresa al passo 2 con backward preparatorio): il lettore vero le accetta? Poi alterazioni.
Il lettore pretende il passo 5.001: le ricevute vere (passo 3) sono copiate cambiando solo nome del file e campo 'update'."""
import copy, json, shutil, sys, tempfile
from pathlib import Path

CLONE, RUNS = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(CLONE / "scripts")); sys.path.insert(0, str(CLONE / "src"))
from release import contrastive_long_readout as R
from wearusfm.training import ddp_layout as L

def staged(src, mutate=None):
    tmp = tempfile.TemporaryDirectory(); out = Path(tmp.name)
    for rank in range(4):
        rec = json.loads((src / f"ddp_resume_warmup.step0000003.rank{rank}.json").read_text())
        assert rec["update"] == 3
        rec["update"] = 5001
        (out / f"ddp_resume_warmup.step0005001.rank{rank}.json").write_text(json.dumps(rec, indent=2))
    if mutate: mutate(out)
    return tmp, out

def attempt(label, src, arm, mutate=None):
    tmp, out = staged(src, mutate)
    try:
        res = R.warm_receipts(out, arm); print(f"ACCETTATO  {label}: {len(res)} ricevute")
    except Exception as exc:
        print(f"RIFIUTATO  {label}: {type(exc).__name__}: {str(exc)[:110]}")
    tmp.cleanup()

def edit(rank, fn):
    def go(out):
        p = out / f"ddp_resume_warmup.step0005001.rank{rank}.json"; rec = json.loads(p.read_text()); fn(rec); p.write_text(json.dumps(rec))
    return go

for run in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.is_symlink()):
    print(f"##### {run.name}")
    for arm in ("C0", "CN", "CR"):
        src = run / arm / "resumed"
        first = json.loads((src / "ddp_resume_warmup.step0000003.rank0.json").read_text())
        if arm == "C0":
            print("chiavi della ricevuta vera:", sorted(first), "| voci di confine:", len(first["before"]), "= insieme atteso:", set(first["before"]) == R.BOUNDARY)
            print("tipi:", {k: type(first[k]).__name__ for k in ("schema", "arm", "rank", "world_size", "update", "failure")},
                  "| voci non esadecimali a 64 cifre:", [k for k, v in first["before"].items() if k != "grad_none" and not (isinstance(v, str) and len(v) == 64)])
        attempt(f"{arm}: quattro ricevute vere del backward preparatorio", src, arm)
        summ = json.loads((src / "summary.json").read_text())
        print(f"   riepilogo vero della ripresa: contrastive_resume_warmup={summ.get('contrastive_resume_warmup')} stopped={summ.get('stopped')!r} steps={summ.get('steps')}"
              f" world_size={summ.get('world_size')} workers_per_rank={summ.get('workers_per_rank')} batch_per_process={summ.get('batch_per_process')}"
              f" optimizer_updates={summ.get('contrastive', {}).get('optimizer_updates')} chiavi contrastive={sorted(summ.get('contrastive', {}))[:8]}")
        for upd, phase, folder in ((2, "initial", run / arm / "continuous"), (3, "resume", src)):
            recs = [L._load(folder, arm, upd, r, 4, phase) for r in range(4)]
            print(f"   ricevute vere dei gruppi DDP al passo {upd} ({phase}): 4 lette dal lettore vero, uguali fra i rank: {all(r['layout'] == recs[0]['layout'] for r in recs)};"
                  f" gruppi {len(recs[0]['layout'])}, parametri {sum(len(b['members']) for b in recs[0]['layout'])}, device {recs[0]['device']}")
        a = [L._load(run / arm / "continuous", arm, 2, r, 4, "initial")["layout"] for r in range(4)]
        b = [L._load(src, arm, 3, r, 4, "resume")["layout"] for r in range(4)]
        print(f"   gruppi dopo la ripresa = gruppi della fase iniziale, su tutti i rank: {a == b}")
    src = run / "CN" / "resumed"
    attempt("CN: manca la ricevuta del rank 3", src, "CN", lambda out: (out / "ddp_resume_warmup.step0005001.rank3.json").unlink())
    attempt("CN: una quinta ricevuta a un altro passo", src, "CN", lambda out: (out / "ddp_resume_warmup.step0005002.rank0.json").write_text("{}"))
    attempt("CN: ricevute lette come braccio CR", src, "CR")
    attempt("CN: 'failure' valorizzato sul rank 1", src, "CN", edit(1, lambda r: r.__setitem__("failure", "x")))
    attempt("CN: 'backward_failure' valorizzato sul rank 2", src, "CN", edit(2, lambda r: r.__setitem__("backward_failure", "x")))
    attempt("CN: 'boundary_failure' assente sul rank 0", src, "CN", edit(0, lambda r: r.pop("boundary_failure")))
    attempt("CN: una voce di confine diversa dopo il preparatorio", src, "CN", edit(0, lambda r: r["after"].__setitem__("optimizer", "0" * 64)))
    attempt("CN: prima e dopo uguali ma con una voce in meno", src, "CN", edit(0, lambda r: (r["before"].pop("numpy_rng"), r["after"].pop("numpy_rng"))))
    attempt("CN: gradienti presenti prima del preparatorio (grad_none falso)", src, "CN", edit(0, lambda r: (r["before"].__setitem__("grad_none", False), r["after"].__setitem__("grad_none", False))))
    attempt("CN: impronta non esadecimale", src, "CN", edit(0, lambda r: (r["before"].__setitem__("student", "x"), r["after"].__setitem__("student", "x"))))
    attempt("CN: rank scritto come booleano", src, "CN", edit(1, lambda r: r.__setitem__("rank", True)))
    attempt("CN: world_size 2", src, "CN", edit(1, lambda r: r.__setitem__("world_size", 2)))
    attempt("CN: passo 5002 nel campo", src, "CN", edit(1, lambda r: r.__setitem__("update", 5002)))
    attempt("CN: schema diverso", src, "CN", edit(1, lambda r: r.__setitem__("schema", "neutral_backward_v0")))
