#!/bin/zsh
# uso: run.sh nome (senza .py)
D=/Users/simonebenatti/wearusfm_local/review_spatial_20261229/maschere
cd /Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests/cpu
perl -e 'alarm 290; exec @ARGV' ~/.venvs/wearusfm-tok/bin/python $D/$1.py > $D/$1.out.txt 2>&1; echo "codice $?"; cat $D/$1.out.txt
