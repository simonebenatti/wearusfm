#!/bin/bash
# Gira sul login di Leonardo, in sola lettura: controlla il checkout di campagna e valida la release senza addestrare
set -u
export SHA="$1"
export CODE_DIR="$WORK/wearusfm_campaigns/contrastive-c0-recovery-20261226" EXPECTED_SHA="$SHA" TORCH_DIST_INIT_BARRIER=1
echo "inizio $(date '+%d/%m %H:%M:%S')"
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup || { echo "code_dir_setup: FALLITO"; exit 2; }
module purge; module load profile/deeplrn; module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$CODE_DIR" || exit 2
python3 scripts/release/c0_review.py check; echo "c0_review check: uscita $?"
python3 scripts/release/c0_recovery.py run --validate-only; echo "validate-only: uscita $?"
echo "fine $(date '+%d/%m %H:%M:%S')"
