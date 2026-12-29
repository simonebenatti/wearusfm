#!/bin/bash
#SBATCH --account=IscrB_WearUsFM
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Exact site, memory, CPU and walltime limits are checked in delta19.jobs.
set -euo pipefail
: "${WORK:?}" "${SCRATCH:?}" "${CODE_DIR:?}" "${EXPECTED_SHA:?}" "${SLURM_JOB_ID:?}" "${DELTA19_REVIEW:?}"
[[ $# == 2 && "$CODE_DIR" == "$WORK/wearusfm_campaigns/delta19-20261229" ]]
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
export PYTHONPATH="$CODE_DIR/src:$CODE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" PYTHONDONTWRITEBYTECODE=1
exec python3 -B -m delta19.jobs "$1" "$2"
