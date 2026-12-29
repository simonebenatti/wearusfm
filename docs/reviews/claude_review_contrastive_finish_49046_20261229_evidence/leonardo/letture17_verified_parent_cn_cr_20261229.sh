# Sola lettura, solo WORK e contabilita'. Esegue la funzione vera che la validazione di CN-39237 e CR-39237 chiamera'
# per prima (contrastive_extension_jobs.verified_parent(arm, 39237, signed): ricevute a 5.000 e 19.618, vincolo storico,
# contabilita', file, osservazioni riprodotte), con il codice del checkout del recupero (funzione identica nel candidato)
# e i pin dei genitori del vincolo originale, che sono quelli del blocco di describe. C0 come riscontro (gia' superato
# in produzione dal recupero). Poi i campi dell'archivio del recupero che verify_completed del candidato confronta.
set -u
W=/leonardo_work/IscrB_WearUsFM
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
module purge >/dev/null 2>&1
module load profile/deeplrn >/dev/null 2>&1
module load cineca-ai/4.3.0 >/dev/null 2>&1
source "$W/venv_wearusfm/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B - <<'PY'
import json, sys, time, resource
from pathlib import Path
CODE = "/leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/contrastive-c0-recovery-20261226"
sys.path.insert(0, CODE + "/src"); sys.path.insert(0, CODE + "/scripts")
from release import contrastive_extension_jobs as base
from release import c0_recovery
def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime
pins = json.load(open(CODE + "/results/infra/contrastive_targets_20261118/c0_recovery_20261226/original_binding.json"))["parent_pins"]
print("pin dei genitori letti dal vincolo originale: bracci", sorted(pins), "| ricevute:", {a: pins[a]["receipt"][:16] for a in sorted(pins)})
signed = {"parent_pins": pins}
print("== A. verified_parent(arm, 39237, signed): la funzione vera")
for arm in ("CN", "CR", "C0"):
    t, c = time.time(), cpu()
    try:
        rec = base.verified_parent(arm, 39237, signed)
        print("  %s: SUPERATO | restituisce la ricevuta di %s, job %s (%s), stato %s, %d file | checkpoint %s" % (
            arm, rec["cell"], rec["slurm_job_id"], type(rec["slurm_job_id"]).__name__, rec["status"], len(rec["files"]), rec["files"]["checkpoint.pt"]["sha256"][:16]))
    except Exception as exc:
        print("  %s: FALLITO: %s: %s" % (arm, type(exc).__name__, exc))
    print("     tempo reale %.1f s, CPU %.1f s" % (time.time() - t, cpu() - c))
print("== B. archivio del recupero: campi che verify_completed del candidato confronta")
REC = c0_recovery.ARCHIVE
print("  archivio:", str(REC).replace("/leonardo_work/IscrB_WearUsFM/", ""), "| checkout del recupero:", str(c0_recovery.CHECKOUT).replace("/leonardo_work/IscrB_WearUsFM/", ""))
release = json.load(open(REC / "release.json")); alloc = json.load(open(REC / "allocation.json")); scan = json.load(open(REC / "input_check.json"))
for k in ("deployment_commit", "parent_slurm_job_id", "review_pin", "arm", "endpoint", "preparation_s", "time_limit_s", "campaign", "recovery_campaign"):
    print("  release.%s = %r (%s)" % (k, release.get(k), type(release.get(k)).__name__))
print("  allocation.json =", alloc, "| tipi:", {k: type(v).__name__ for k, v in alloc.items()})
try:
    c0_recovery.check_totals(scan); print("  check_totals sull'input_check archiviato: SUPERATO | impronta", scan["metadata_and_header_inventory_sha256"][:16], "| preparation_s", scan["preparation_s"])
except Exception as exc:
    print("  check_totals: FALLITO:", type(exc).__name__, exc)
rec = json.load(open(REC / "phase_receipt.json"))
need = {"checkpoint.pt", "checkpoint_predecay.pt", "summary.json", "metrics.jsonl", "config.json", "release.json", "allocation.json", "input_check.json", "first_update.json", "C0.39237.config.json"}
print("  file richiesti da verify_completed presenti nella ricevuta:", need.issubset(rec["files"]), "| mancanti:", sorted(need - set(rec["files"])))
print("  nomi che stage copiera' in C0-49046:", sorted(n for n in rec["files"] if n in ("checkpoint.pt", "summary.json", "metrics.jsonl") or n.startswith("ddp_")).__len__(), "file |",
      sorted({n.split(".rank")[0] for n in rec["files"] if n.startswith("ddp_")}))
print("CPU totale del processo: %.1f s" % cpu())
PY
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
