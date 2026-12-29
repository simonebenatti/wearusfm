#!/bin/zsh
# riesegue gli script dei revisori (uno alla volta, limite 290 s) e salva l'uscita qui
R=/Users/simonebenatti/wearusfm_local/review_spatial_20261229; V=$R/verifica_segnale
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests/cpu
cd $R/wt
for f in "$@"; do
  n=${f:t:r}; d=${f:h}
  perl -e 'alarm 290; exec @ARGV' ~/.venvs/wearusfm-tok/bin/python $R/$f > $V/rifatto_${n}.out.txt 2>&1; c=$?
  if diff -q $R/$d/${n}.out.txt $V/rifatto_${n}.out.txt >/dev/null; then e=IDENTICA; else e=DIVERSA; fi
  echo "$n codice=$c uscita $e" >> $V/riesegui.out.txt
done
echo FINE "$@" >> $V/riesegui.out.txt
