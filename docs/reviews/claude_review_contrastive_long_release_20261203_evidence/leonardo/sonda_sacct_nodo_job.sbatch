#!/bin/bash
#SBATCH --account=IscrB_WearUsFM
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/%x_%j.out

# Sonda di sola lettura: `sacct` risponde da un nodo di calcolo di boost_usr_prod, dentro un job?
# Regola di lettura e motivo: sonda_sacct_nodo_20261203.md, nella stessa cartella, pubblicata prima dell'invio.
#
# Ogni continuazione della campagna contrastive-long-20261203 fa questa lettura all'avvio, una volta sola, con un limite di
# 30 secondi (scripts/release/contrastive_long_jobs.py, first_phase_pins, commit d58b12f0; file identico nel commit in
# esecuzione 08f92811), e si ferma se la riga non e' esattamente quella attesa. Qui la lettura si fa due volte su un job
# gia' concluso (REF_ID):
#   Q2  per prima: nell'ambiente del launcher dei training (stessi moduli, stesso venv), con la stessa riga Python del
#       controllore. E' la lettura che decide l'esito.
#   Q1  dopo: da bash, nell'ambiente del job cosi' com'e'. Serve solo a capire un eventuale fallimento di Q2.
# L'esito e' la sola riga ESITO_SONDA=A, B oppure N, stampata prima della diagnostica. Se quella riga manca, l'esito e' N.
#
# Che cosa NON fa: non usa GPU, non invia e non cancella job, non tocca le cartelle della campagna, non scrive nel venv.
# Scrive solo il proprio log (riga --output) e un file temporaneo per lo stderr di Q1, cancellato subito dopo Q1.
# Il job esce con 0 qualunque sia l'esito: COMPLETED non vuol dire A. Passa da scripts/submit_job.py con --script-stdin.

set -uo pipefail
REF_ID=65366639
REF_NAME=CONTRAST-CN-RESTART545-20261121
REF_ROW="$REF_ID|$REF_NAME|COMPLETED|0:0"   # riga letta dal login il 03/12/2026 (letture5_ssh_nodi_20261203.out.txt)

echo "sonda sacct da un nodo di calcolo, sola lettura"
echo "job ${SLURM_JOB_ID:-?} nome ${SLURM_JOB_NAME:-?} partizione ${SLURM_JOB_PARTITION:-?} qos ${SLURM_JOB_QOS:-?} codice ${EXPECTED_SHA:-non dichiarato}"
echo "nodo $(hostname) $(date '+%d/%m/%Y %H:%M:%S')"
echo "riga attesa: $REF_ROW"

echo "== Q2, per prima: ambiente del launcher dei training, stessa riga Python del controllore"
(
  # Sottoshell: moduli e venv non restano nel resto del job, e un errore qui dentro non ferma il job.
  module purge || exit 10
  module load profile/deeplrn || exit 10
  module load cineca-ai/4.3.0 || exit 10
  [ -r "${WORK:-/assente}/venv_wearusfm/bin/activate" ] || exit 10
  source "$WORK/venv_wearusfm/bin/activate" || exit 10
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  echo "moduli: $(module -t list 2>&1 | tr '\n' ' ')"
  echo "python3: $(command -v python3 || echo ASSENTE) $(python3 --version 2>&1); sacct: $(command -v sacct || echo ASSENTE)"
  cd / || exit 10   # con "python3 -" la cartella corrente entra in sys.path: nessun file del job o della home fra i moduli
  python3 - "$REF_ID" "$REF_NAME" <<'PY'
import subprocess
import sys
import time

slurm_id, name = sys.argv[1], sys.argv[2]
t0 = time.monotonic()
try:
    row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", slurm_id, "-o", "JobIDRaw,JobName,State,ExitCode"],
                                  text=True, timeout=30).strip().split("|")
except Exception as exc:  # sacct assente, uscita diversa da 0, nessuna risposta entro 30 secondi
    print("errore: %s: %s" % (type(exc).__name__, exc))
    print("secondi: %.3f" % (time.monotonic() - t0))
    sys.exit(4)
print("riga letta: " + "|".join(row))
print("secondi: %.3f" % (time.monotonic() - t0))
sys.exit(0 if row == [slurm_id, name, "COMPLETED", "0:0"] else 3)
PY
)
Q2_RC=$?
case "$Q2_RC" in
  0) Q2=UGUALE;;
  3) Q2=DIVERSA;;
  4) Q2=ERRORE;;
  10) Q2=AMBIENTE_NON_CARICATO;;
  *) Q2=NON_ESEGUITA;;
esac
echo "Q2=$Q2 (uscita $Q2_RC: 0 riga uguale; 3 riga diversa; 4 errore, assenza o silenzio di sacct; 10 moduli o venv non caricati; altro: la shell o Python si sono fermati prima della lettura)"

echo "== Q1, dopo: ambiente del job cosi' com'e', da bash, un tentativo, limite 30 secondi"
echo "sacct: $(command -v sacct || echo ASSENTE)"
ERRF=$(mktemp) || ERRF=/dev/null
T0=$(date +%s%N)
Q1_OUT=$(timeout -k 5 30 sacct -X -n -P -j "$REF_ID" -o JobIDRaw,JobName,State,ExitCode 2>"$ERRF"); Q1_RC=$?
T1=$(date +%s%N)
echo "uscita: $Q1_RC (124 o 137 = nessuna risposta entro 30 secondi, 137 se e' servito il KILL; 127 = sacct assente); millisecondi: $(( (T1 - T0) / 1000000 ))"
echo "stdout: ${Q1_OUT:-<vuoto>}"
echo "stderr: $(head -c 600 "$ERRF" | tr '\n' ' ')"
[ "$ERRF" = /dev/null ] || rm -f "$ERRF"
if [ "$Q1_RC" -eq 0 ] && [ "$Q1_OUT" = "$REF_ROW" ]; then Q1=UGUALE; else Q1=DIVERSA; fi
echo "Q1=$Q1"

case "$(hostname)" in lrdn*) NODO_OK=1;; *) NODO_OK=0;; esac
if [ "${SLURM_JOB_PARTITION:-}" != boost_usr_prod ] || [ "$NODO_OK" -ne 1 ]; then
  ESITO=N; MOTIVO="il job non e' su un nodo di calcolo di boost_usr_prod"
elif [ "$Q2" = UGUALE ]; then
  ESITO=A; MOTIVO="la lettura del controllore riesce dal nodo, nell'ambiente dei training; Q1=$Q1 (se DIVERSA va riferito insieme all'esito)"
elif [ "$Q2" = DIVERSA ] || [ "$Q2" = ERRORE ]; then
  ESITO=B; MOTIVO="la lettura del controllore non e' riuscita dal nodo in questo momento; Q1=$Q1 (UGUALE: se l'errore di Q2 e' un timeout o un errore di connessione vale come interruzione momentanea, altrimenti e' un indizio che il problema sia nell'ambiente dei training; DIVERSA: nodo o accounting, la causa si legge nelle righe di Q1)"
else
  ESITO=N; MOTIVO="la lettura del controllore non e' stata eseguita ($Q2): l'ambiente dei training non si e' caricato o Python non e' partito nel job di prova, da segnalare perche' e' lo stesso ambiente del launcher; vale solo Q1=$Q1"
fi
echo "ESITO_SONDA=$ESITO ($MOTIVO)"

echo "== diagnostica, dopo l'esito"
timeout -k 5 20 scontrol show config 2>&1 | grep -E '^AccountingStorage(Host|Port|Type) ' | sed 's/^/  /'
H=$(timeout -k 5 20 scontrol show config 2>/dev/null | awk '$1=="AccountingStorageHost" {print $3}')
if [ -n "$H" ]; then
  if timeout -k 5 20 getent hosts "$H" >/dev/null 2>&1; then R="nome risolto"; else R="nome non risolto"; fi
  echo "  $H visto dal nodo: $R"   # nessun indirizzo nel log
fi
echo "fine $(date '+%d/%m/%Y %H:%M:%S')"
exit 0
