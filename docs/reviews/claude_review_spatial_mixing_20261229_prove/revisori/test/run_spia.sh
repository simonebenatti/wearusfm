#!/bin/zsh
# uso: run_mut.sh <src> <uscita> <args pytest...>
SRC=$1; OUT=$2; shift 2
cd /Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=${SRC}:scripts:tests/cpu:/Users/simonebenatti/wearusfm_local/review_spatial_20261229/test
~/.venvs/wearusfm-tok/bin/python -c "import wearusfm; print(wearusfm.__file__)" > $OUT
~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider --tb=line -rf --basetemp <cartella-temporanea>/pt_test "$@" >> $OUT 2>&1
echo "exit $?" >> $OUT
