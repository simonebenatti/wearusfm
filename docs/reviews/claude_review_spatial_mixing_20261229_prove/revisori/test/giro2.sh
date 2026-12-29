#!/bin/zsh
T=/Users/simonebenatti/wearusfm_local/review_spatial_20261229/test; PY=~/.venvs/wearusfm-tok/bin/python; mkdir -p $T/mutanti_lacune
for m in $($PY $T/mutate.py --list | grep -E '^(05|06a|07|20|21|23|24|28|29|32|33|40)_'); do
  $PY $T/mutate.py $m; $T/run_mut.sh $T/mut/src $T/mutanti_lacune/$m.out.txt $T/test_lacune_spatial.py
  echo "$m $(grep -E 'passed|failed' $T/mutanti_lacune/$m.out.txt | tail -1) :: $(grep '^FAILED' $T/mutanti_lacune/$m.out.txt | sed 's/ - .*//;s/.*:://' | tr '\n' ' ')"
done; $PY $T/mutate.py none; echo FINITO
