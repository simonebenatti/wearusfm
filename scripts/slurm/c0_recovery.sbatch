#!/bin/bash
#SBATCH --account=IscrB_WearUsFM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=240G
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --output=/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/%x_%j.err

set -euo pipefail
: "${WORK:?}" "${SCRATCH:?}" "${CODE_DIR:?}" "${EXPECTED_SHA:?}" "${SLURM_JOB_ID:?}"
[[ $# == 1 && "$1" == C0-39237 && "$CODE_DIR" == "$WORK/wearusfm_campaigns/contrastive-c0-recovery-20261226" ]]
[[ "${TORCH_DIST_INIT_BARRIER:-}" == 1 ]]
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec python3 scripts/release/c0_recovery.py run
