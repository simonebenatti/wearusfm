#!/bin/bash
set -euo pipefail
: "${WORK:?}" "${CODE_DIR:?}" "${EXPECTED_SHA:?}" "${SLURM_JOB_ID:?}"
[[ "${SLURM_RESTART_COUNT:-0}" == 0 && "${SLURM_JOB_NAME:?}" == POSEMEM-analysis-20261227 ]]
[[ "${CAMPAIGN:?}" == pose_memory_20261227 && "${CAMPAIGN_SHA:?}" == "$EXPECTED_SHA" ]]
[[ "$WORK" == /leonardo_work/IscrB_WearUsFM && "$CODE_DIR" == "$WORK/wearusfm_campaigns/$CAMPAIGN" ]]
[[ "${SLURM_JOB_PARTITION:?}" == lrd_all_serial && "${SLURM_JOB_NUM_NODES:?}" == 1 ]]
[[ "${SLURM_NTASKS:?}" == 1 && "${SLURM_CPUS_PER_TASK:?}" == 2 && "${SLURM_MEM_PER_NODE:?}" == 16384 ]]
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export PYTHONPATH="$CODE_DIR:$CODE_DIR/src:$CODE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
OUT="$WORK/wearusfm_runs/results/$CAMPAIGN"
[[ ! -e "$OUT" && ! -L "$OUT" ]]
python3 -c 'import json
from scripts.pose_memory.launch import PLAN, check_release
check_release(json.loads(PLAN.read_bytes()))'
exec python3 -m scripts.pose_memory.run --out "$OUT"
