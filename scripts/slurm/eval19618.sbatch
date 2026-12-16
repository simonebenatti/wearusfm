#!/bin/bash
#SBATCH --account=IscrB_WearUsFM
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The reviewed command supplies partition, GPU, cores, memory and exact wall time.
set -euo pipefail
: "${WORK:?}" "${SCRATCH:?}" "${CODE_DIR:?}" "${EXPECTED_SHA:?}" "${SLURM_JOB_ID:?}"
[[ $# == 2 && "$CODE_DIR" == "$WORK/wearusfm_campaigns/contrastive-eval19618-20261216" ]]
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
case "${SLURM_JOB_PARTITION:?}" in
    boost_usr_prod) threads=1 ;;
    lrd_all_serial) threads="${SLURM_CPUS_PER_TASK:?}"; export CUDA_VISIBLE_DEVICES="" ;;
    *) exit 2 ;;
esac
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" PYTHONDONTWRITEBYTECODE=1
exec python3 -B scripts/release/eval19618_jobs.py run "$1" "$2"
