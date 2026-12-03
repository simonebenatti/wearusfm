"""Punto 3: preserve, first_phase_pins ed execute VERI in una radice temporanea.
Sostituiti solo: comandi SLURM (sacct, scontrol), binding, trainer e rilettura O-A/O-B della fase 1
(che richiederebbe un'uscita GPU vera). Nessun file del clone viene scritto."""
import copy, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

CLONE = Path(sys.argv[1])
sys.path.insert(0, str(CLONE / "scripts")); sys.path.insert(0, str(CLONE / "src"))
from release import contrastive_long_jobs as J
from release import contrastive_long_readout as RD

BINDING = {"review_commit": "a" * 40, "reviewed_commit": "d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545", "deployment_commit": "b" * 40}
OBS = {"status": "PASSED", "arm": "CN", "endpoint": 5000, "profiles": {"numeric_profile.rank0.json": "x"}, "O-A": {"parameters": 270}, "O-B": {"values_compared": 2086}}
STATE = {"sacct": "ok", "obs": OBS, "scontrol_time": "08:05:00", "trainer": "interrupted", "run_calls": []}
REAL_VERIFY = RD.verify_phase
REAL_COPY = shutil.copyfile

def fake_check_output(cmd, **kw):
    if cmd[0] == "sacct":
        mode = STATE["sacct"]
        if mode == "missing": raise FileNotFoundError(2, "No such file or directory", "sacct")
        if mode == "timeout": raise subprocess.TimeoutExpired(cmd, 30)
        if mode == "unreachable": raise subprocess.CalledProcessError(1, cmd, "sacct: error: Unable to connect to slurmdbd")
        rows = {"ok": "70000001|CONTRAST-LONG-CN-5000-20261203|COMPLETED|0:0\n", "running": "70000001|CONTRAST-LONG-CN-5000-20261203|RUNNING|0:0\n",
                "completing": "70000001|CONTRAST-LONG-CN-5000-20261203|COMPLETING|0:0\n", "failed": "70000001|CONTRAST-LONG-CN-5000-20261203|FAILED|1:0\n",
                "othername": "70000001|CONTRAST-LONG-CR-5000-20261203|COMPLETED|0:0\n", "empty": "\n",
                "tworows": "70000001|CONTRAST-LONG-CN-5000-20261203|COMPLETED|0:0\n70000001|CONTRAST-LONG-CN-5000-20261203|COMPLETED|0:0\n"}
        return rows[mode]
    if cmd[0] == "scontrol":
        n = cmd[-1]
        return (f"JobId={n} JobName=CONTRAST-LONG-CN-19618-20261203 UserId=u(1) QOS=normal JobState=RUNNING TimeLimit={STATE['scontrol_time']} "
                f"Partition=boost_usr_prod NumNodes=1 NumCPUs=32 NumTasks=1 CPUs/Task=32 ReqTRES=cpu=32,mem=240G,node=1,billing=32,gres/gpu=4 "
                f"AllocTRES=cpu=32,mem=240G,node=1,billing=32,gres/gpu=4 Comment=wearusfm:CONTRAST-LONG-CN-19618-20261203\n")
    raise AssertionError(cmd)

def fake_verify(out, arm, endpoint):
    return copy.deepcopy(STATE["obs"]) if endpoint == 5000 else REAL_VERIFY(out, arm, endpoint)

def fake_run(cmd, check=True, **kw):
    STATE["run_calls"].append("validate" if cmd[-1] == "--validate-only" else "trainer")
    if cmd[-1] == "--validate-only":
        return subprocess.CompletedProcess(cmd, 0)
    out = Path(cmd[cmd.index("--out-dir") + 1])
    if STATE["trainer"] == "interrupted":   # il trainer riparte, avanza fino a 7.000 e viene ucciso
        with (out / "metrics.jsonl").open("a") as f:
            for step in range(5001, 7001): f.write(json.dumps({"step": step, "grad_norm": 1.0}) + "\n")
        (out / "checkpoint.pt").write_bytes(b"parziale a 7000" * 1000)
        (out / "summary.json").write_text(json.dumps({"stopped": "time_limit", "steps": 7000, "world_size": 4}))
        raise subprocess.CalledProcessError(143, cmd)
    raise AssertionError(STATE["trainer"])

J.subprocess.check_output = fake_check_output
J.subprocess.run = fake_run
RD.verify_phase = fake_verify
J.require_binding = lambda: dict(BINDING)
J.CHECKOUT = J.ROOT
os.environ["EXPECTED_SHA"] = BINDING["deployment_commit"]

def fresh():
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    J.RUNS, J.ARCHIVE = root / "scratch/long", root / "work/archive"
    out, control = J.RUNS / "runs/CN", J.RUNS / "control/CN-5000"
    out.mkdir(parents=True); control.mkdir(parents=True)
    recipe = json.loads((RD.BENCHMARK / "CN/config.json").read_bytes()); recipe["max_steps"] = 5000; recipe["schedule"]["keep_checkpoints"] = [5000, 19618]
    (out / "checkpoint.pt").write_bytes(os.urandom(300_000)); (out / "checkpoint_step0005000.pt").write_bytes(b"k" * 1000)
    (out / "summary.json").write_text(json.dumps({"stopped": "max_steps", "steps": 5000}))
    (out / "config.json").write_text(json.dumps(recipe))
    (out / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "grad_norm": 1.0}) + "\n" for s in range(1, 5001)))
    for extra in ("pose_panel.jsonl", "fixed_eval.jsonl", "pose_provenance.json", "origin_sessions.json"): (out / extra).write_text("{}\n")
    for r in range(4):
        (out / f"numeric_profile.rank{r}.json").write_text(json.dumps({"rank": r}))
        (out / f"ddp_layout.step0005000.rank{r}.json").write_text(json.dumps({"rank": r, "update": 5000}))
    (control / "CN.5000.config.json").write_text("{}"); (control / "release.json").write_text("{}")
    os.environ["SLURM_JOB_ID"] = "70000001"
    STATE.update(sacct="ok", obs=OBS, scontrol_time="08:05:00", trainer="interrupted", run_calls=[])
    shutil.copyfile = REAL_COPY
    rec = J.preserve("CN-5000", dict(BINDING), out, control, J.ARCHIVE / "CN/5000", [], copy.deepcopy(OBS))
    assert rec["status"] == "PASSED", rec
    return tmp, out, control, J.ARCHIVE / "CN/5000"

def show(label, fn):
    try:
        res = fn()
        print(f"ACCETTATO  {label}" + (f": {res}" if res is not None else ""))
    except Exception as exc:
        print(f"RIFIUTATO  {label}: {type(exc).__name__}: {str(exc)[:170]}")

def rewrite_both(archive, control, fn):   # altera in modo identico le due copie della ricevuta
    for p in (archive / "phase_receipt.json", control / "phase_receipt.json"):
        rec = json.loads(p.read_text()); fn(rec); p.write_text(json.dumps(rec, indent=2) + "\n")

print("=== A. preserve della fase 1 (vero) ===")
tmp, out, control, archive = fresh()
rec = json.loads((archive / "phase_receipt.json").read_text())
print("stato:", rec["status"], "| file archiviati:", sorted(rec["files"]))
print("ricevuta su WORK = ricevuta di controllo su SCRATCH:", J.identity(archive / "phase_receipt.json") == J.identity(control / "phase_receipt.json"))
print("restano solo su SCRATCH:", sorted(p.name for p in out.iterdir() if p.name not in rec["files"]))
tmp.cleanup()

print("=== B. first_phase_pins (vero): ammissione della continuazione ===")
def case(label, mutate=None, binding=BINDING, **state):
    tmp, out, control, archive = fresh()
    STATE.update(state)
    if mutate: mutate(out, control, archive)
    show(label, lambda: sorted(J.first_phase_pins(out, archive, "CN", dict(binding))))
    tmp.cleanup()
case("fase 1 integra, sacct COMPLETED 0:0")
case("ricevuta d'archivio assente", lambda o, c, a: (a / "phase_receipt.json").unlink())
case("ricevuta di controllo su SCRATCH assente", lambda o, c, a: (c / "phase_receipt.json").unlink())
case("ricevuta di controllo diversa da quella d'archivio", lambda o, c, a: (c / "phase_receipt.json").write_text((c / "phase_receipt.json").read_text() + " "))
def flip(p):
    b = bytearray(p.read_bytes()); b[100] ^= 1; p.write_bytes(bytes(b))
case("un bit cambiato nel checkpoint su WORK", lambda o, c, a: flip(a / "checkpoint.pt"))
case("un bit cambiato nel checkpoint su SCRATCH", lambda o, c, a: flip(o / "checkpoint.pt"))
case("una riga aggiunta alle metriche su SCRATCH", lambda o, c, a: (o / "metrics.jsonl").open("a").write('{"step": 5001}\n'))
case("ricevuta del layout del rank 2 sparita da WORK", lambda o, c, a: (a / "ddp_layout.step0005000.rank2.json").unlink())
case("sacct: fase 1 ancora RUNNING", sacct="running")
case("sacct: fase 1 COMPLETING", sacct="completing")
case("sacct: fase 1 FAILED 1:0", sacct="failed")
case("sacct: riga di un altro job logico", sacct="othername")
case("sacct: nessuna riga", sacct="empty")
case("sacct: due righe", sacct="tworows")
case("sacct assente sul nodo (comando non trovato)", sacct="missing")
case("sacct senza risposta entro 30 s", sacct="timeout")
case("sacct non raggiunge l'accounting (uscita 1)", sacct="unreachable")
case("ricevuta di un'altra release (binding diverso)", binding={**BINDING, "deployment_commit": "c" * 40})
case("rilettura indipendente O-A/O-B diversa dalla ricevuta", obs={**OBS, "O-B": {"values_compared": 2085}})
case("ricevuta con errori registrati", lambda o, c, a: rewrite_both(a, c, lambda r: r.__setitem__("errors", ["x"])))
case("ricevuta con stato FAILED_REQUIRES_REVIEW", lambda o, c, a: rewrite_both(a, c, lambda r: r.__setitem__("status", "FAILED_REQUIRES_REVIEW")))
case("ricevuta di un altro braccio", lambda o, c, a: rewrite_both(a, c, lambda r: r.__setitem__("arm", "CR")))
case("ricevuta senza il pin del checkpoint", lambda o, c, a: rewrite_both(a, c, lambda r: r["files"].pop("checkpoint.pt")))
case("ricevuta senza numero di job SLURM", lambda o, c, a: rewrite_both(a, c, lambda r: r.__setitem__("slurm_job_id", None)))

print("=== C. preserve (vero) quando qualcosa va storto ===")
def pcase(label, prepare, errors=()):
    tmp, out, control, archive = fresh()
    cell_control = J.RUNS / "control/CN-19618"; cell_control.mkdir(); (cell_control / "release.json").write_text("{}")
    target = J.ARCHIVE / "CN/19618"
    prepare(out, target)
    try:
        rec = J.preserve("CN-19618", dict(BINDING), out, cell_control, target, list(errors), {})
        print(f"{label}: stato {rec['status']}; errori {[e[:70] for e in rec['errors']]}; ricevuta su WORK: {(target / 'phase_receipt.json').exists()}; ricevuta di controllo: {(cell_control / 'phase_receipt.json').exists()}")
    except Exception as exc:
        print(f"{label}: ECCEZIONE {type(exc).__name__}: {str(exc)[:120]}")
    finally:
        shutil.copyfile = REAL_COPY
    tmp.cleanup()
pcase("trainer fallito (errori gia' presenti)", lambda o, t: None, errors=["trainer/preparation: CalledProcessError"])
pcase("cartella d'archivio gia' esistente", lambda o, t: t.mkdir(parents=True))
pcase("checkpoint mancante", lambda o, t: (o / "checkpoint.pt").unlink())
def quota(o, t):
    def failing(src, dst):
        if Path(src).name == "checkpoint.pt": raise OSError(122, "Disk quota exceeded", str(dst))
        return REAL_COPY(src, dst)
    shutil.copyfile = failing
pcase("quota di WORK esaurita durante la copia del checkpoint", quota)

print("=== D. execute (vero) per CN-19618 ===")
def ecase(label, after=None, **state):
    tmp, out, control, archive = fresh()
    before = {p.name: J.identity(p) for p in archive.iterdir()}
    scratch_before = J.identity(out / "checkpoint.pt")
    os.environ["SLURM_JOB_ID"] = "70000002"
    STATE.update(state); STATE["run_calls"] = []
    cell_control, target = J.RUNS / "control/CN-19618", J.ARCHIVE / "CN/19618"
    try:
        J.execute("CN-19618", False); outcome = "TERMINATO SENZA ERRORE"
    except Exception as exc:
        outcome = f"{type(exc).__name__}: {str(exc)[:330]}"
    print(f"-- {label}\n   esito: {outcome}")
    print(f"   chiamate: {STATE['run_calls']}; cartella di controllo creata: {cell_control.exists()}; archivio 19618 creato: {target.exists()}")
    if (target / "phase_receipt.json").exists():
        r = json.loads((target / "phase_receipt.json").read_text())
        print(f"   ricevuta 19618: stato {r['status']}; file copiati {sorted(r['files'])[:4]}...; checkpoint archiviato di {r['files'].get('checkpoint.pt', {}).get('bytes')} byte")
    print(f"   archivio della fase 1 invariato: {before == {p.name: J.identity(p) for p in archive.iterdir()}}; checkpoint su SCRATCH invariato: {scratch_before == J.identity(out / 'checkpoint.pt')}")
    for again, flag in (("secondo tentativo", False), ("controllo d'ingresso dopo il fallimento", True)):
        try:
            J.execute("CN-19618", flag); print(f"   {again}: ACCETTATO")
        except Exception as exc:
            print(f"   {again}: RIFIUTATO {type(exc).__name__}: {str(exc)[:90]}")
    tmp.cleanup()
ecase("continuazione interrotta a 7.000 (trainer ucciso)")
ecase("sacct assente sul nodo di calcolo", sacct="missing")
ecase("fase 1 ancora RUNNING per l'accounting all'avvio (invio con afterok)", sacct="running")
ecase("allocazione diversa dalla cella (TimeLimit 08:00:00)", scontrol_time="08:00:00")

print("=== E. execute (vero) per CN-5000 con uscita gia' presente ===")
tmp, out, control, archive = fresh()
show("CN-5000 con cartelle gia' esistenti", lambda: J.execute("CN-5000", False))
shutil.rmtree(J.RUNS / "control/CN-5000"); shutil.rmtree(J.ARCHIVE / "CN/5000")
show("CN-5000 con la sola uscita su SCRATCH gia' esistente", lambda: J.execute("CN-5000", True))
tmp.cleanup()
