# Sola lettura, solo WORK. Riproduce sul login le tre verifiche che la validazione di C0-49046 fara' sull'archivio
# del recupero (primo aggiornamento, osservazioni della fase, stato finale), con il codice del checkout del recupero
# (moduli identici nel candidato), e ne misura il tempo di CPU (limite del login: 10 minuti per processo).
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
from release.contrastive_extension_readout import verify_first_update, verify_phase
from release import contrastive_extension_jobs as base
def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime
REC = Path("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237")
PAR = Path("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive_targets_long_20261203/C0/19618")
rec = json.load(open(REC / "phase_receipt.json"))
release = json.load(open(REC / "release.json"))
t, c = time.time(), cpu()
try:
    first = verify_first_update(REC, "C0", 39237, release, PAR)
    full = {**first, "cell": "C0-39237", "deployment_commit": release["deployment_commit"], "slurm_job_id": rec["slurm_job_id"]}
    arch = json.load(open(REC / "first_update.json"))
    print("1. primo aggiornamento ricalcolato sull'archivio uguale a first_update.json:", full == arch, "| stato", first.get("status"), "| O-A.updates", first.get("O-A", {}).get("updates"))
except Exception as exc:
    print("1. primo aggiornamento: FALLITO:", type(exc).__name__, exc)
print("   tempo reale %.1f s, CPU %.1f s" % (time.time() - t, cpu() - c))
t, c = time.time(), cpu()
try:
    obs = verify_phase(REC, "C0", 39237, release, PAR)
    print("2. osservazioni della fase ricalcolate sull'archivio uguali alla ricevuta:", obs == rec["observations"], "| metrics", obs["metrics"]["sha256"][:16], "| coverage", obs["coverage"], "| O-A.updates", obs["O-A"]["updates"])
except Exception as exc:
    print("2. osservazioni della fase: FALLITO:", type(exc).__name__, exc)
print("   tempo reale %.1f s, CPU %.1f s" % (time.time() - t, cpu() - c))
t, c = time.time(), cpu()
try:
    base.check_final(REC, "C0", 39237, release, checkout=Path(CODE))
    print("3. stato finale (check_final) sull'archivio: SUPERATO")
except Exception as exc:
    print("3. stato finale: FALLITO:", type(exc).__name__, exc)
print("   tempo reale %.1f s, CPU %.1f s" % (time.time() - t, cpu() - c))
print("CPU totale del processo: %.1f s" % cpu())
PY
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
