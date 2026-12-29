#!/bin/zsh
# giro: due file SPATIAL per ogni mutante
T=/Users/simonebenatti/wearusfm_local/review_spatial_20261229/test
PY=~/.venvs/wearusfm-tok/bin/python
mkdir -p $T/mutanti
for m in $($PY $T/mutate.py --list); do
  [ -f $T/mutanti/$m.out.txt ] && grep -q '^exit' $T/mutanti/$m.out.txt && continue
  $PY $T/mutate.py $m || { echo "$m NON APPLICATO"; continue; }
  $T/run_mut.sh $T/mut/src $T/mutanti/$m.out.txt tests/cpu/test_spatial_mixing.py tests/cpu/test_spatial_mixing_integration.py
  echo "$m $(tail -1 $T/mutanti/$m.out.txt) $(grep -E 'passed|failed' $T/mutanti/$m.out.txt | tail -1)"
done
$PY $T/mutate.py none; echo FINITO
