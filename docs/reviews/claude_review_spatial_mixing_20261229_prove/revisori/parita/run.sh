#!/bin/zsh
# uso: run.sh script.py uscita [wt|wt_base]
W=/Users/simonebenatti/wearusfm_local/review_spatial_20261229
cd $W/${3:-wt}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests/cpu:$W/parita
~/.venvs/wearusfm-tok/bin/python -u $W/parita/$1 > $W/parita/$2 2>&1; echo "codice $?" >> $W/parita/$2
