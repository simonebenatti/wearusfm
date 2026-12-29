#!/bin/zsh
V=/Users/simonebenatti/wearusfm_local/review_spatial_20261229/verifica_struttura; cd ${V:h}/wt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$V/mut/src:scripts:tests/cpu
P=~/.venvs/wearusfm-tok/bin/python; B=<cartella-temporanea>/pt_verifica_struttura
$P -c "import wearusfm; print(wearusfm.__file__)"
for m in $@; do $P $V/mutate_mio.py $m || continue; echo "$m $($P -m pytest -q -p no:cacheprovider --tb=no --basetemp $B tests/cpu/test_spatial_mixing.py tests/cpu/test_spatial_mixing_integration.py 2>&1 | grep -E '^[0-9]+ (passed|failed)')"; done
$P $V/mutate_mio.py none; echo FINITO
