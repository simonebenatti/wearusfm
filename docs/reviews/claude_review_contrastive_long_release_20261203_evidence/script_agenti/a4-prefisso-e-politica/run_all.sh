#!/bin/zsh
W=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rel_agents/a4-prefisso-e-politica
C=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/clone
PY=/Users/simonebenatti/.venvs/wearusfm-tok/bin/python
read ROOT MAN POSE < $W/paths.txt
OUT=$W/out
cd $W
run() { # label src scripts arm max keep warm trace
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=$2:$3:$C/tests/cpu $PY $W/prefix_exp.py worker $2 $1 $4 $5 "$6" $7 "$8" $ROOT $MAN $POSE $OUT \
    > $OUT/$1.log 2>&1 && echo "OK $1" || echo "FAIL $1"
}
for A in C0 CN; do
  T=""; [[ $A == CN ]] && T="4,8"
  run H8k4_$A  $W/hist/src $W/hist/scripts $A 8  "4"       0 "$T"
  run H24_$A   $W/hist/src $W/hist/scripts $A 24 ""        0 ""
  run R8_$A    $C/src      $C/scripts      $A 8  "24,32"   1 ""
  run R24_$A   $C/src      $C/scripts      $A 24 "24,32"   1 ""
  run R24k4_$A $C/src      $C/scripts      $A 24 "4,24,32" 1 ""
done
for A in C0 CN; do
  $PY $W/prefix_exp.py compare $OUT 0 "[[\"R8_$A\",\"R24_$A\",8],[\"R24_$A\",\"R24k4_$A\",24],[\"H8k4_$A\",\"H24_$A\",8],[\"H8k4_$A\",\"R8_$A\",8],[\"H8k4_$A\",\"R24_$A\",8],[\"H24_$A\",\"R24_$A\",24]]"
done
