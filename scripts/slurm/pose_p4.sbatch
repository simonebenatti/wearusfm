#!/bin/bash
set -euo pipefail
: "${CODE_DIR:?}" "${EXPECTED_SHA:?}" "${P4_STAGE:?}" "${P4_PINS:?}" "${WORK:?}"
[[ "${SLURM_RESTART_COUNT:-0}" == 0 ]]
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/src:$CODE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python3 -m scripts.pose_p4.run
