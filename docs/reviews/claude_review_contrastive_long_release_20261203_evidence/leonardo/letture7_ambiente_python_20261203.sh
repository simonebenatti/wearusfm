date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== sul login, nell'ambiente del launcher dei training: l'import di torch cambia l'ambiente del processo Python?"
echo "   (il controllore importa i moduli del progetto, e con loro torch, prima della lettura di sacct; sola lettura,"
echo "    PYTHONDONTWRITEBYTECODE=1, cartella di lavoro /, nessun file del checkout di campagna toccato)"
(
  module purge || exit 10
  module load profile/deeplrn 2>/dev/null || exit 10
  module load cineca-ai/4.3.0 2>/dev/null || exit 10
  source "$WORK/venv_wearusfm/bin/activate" || exit 10
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  cd / || exit 10
  python3 - <<'PY'
import os
import subprocess
import time

before = dict(os.environ)
t0 = time.monotonic()
import torch

after = dict(os.environ)
changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
print("torch %s importato in %.1f secondi" % (torch.__version__, time.monotonic() - t0))
print("variabili d'ambiente cambiate dall'import: %d %s" % (len(changed), changed))
for key in ("PATH", "LD_LIBRARY_PATH", "SLURM_CONF"):
    print("%s: %s" % (key, "uguale" if before.get(key) == after.get(key) else "CAMBIATA"))
row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", "65366639", "-o", "JobIDRaw,JobName,State,ExitCode"],
                              text=True, timeout=30).strip().split("|")
print("lettura del controllore dopo l'import di torch: " + "|".join(row))
PY
)
echo "uscita: $?"
date "+%H:%M:%S"
