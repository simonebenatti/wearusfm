#!/bin/bash
# Sola lettura: sorgente di torch usato per la build di cineca-ai 4.3.0 (stesso percorso scritto nel log del job).
export LC_ALL=C
F=/leonardo/prod/build/libraries/cineca-ai/4.3.0/none/BA_WORK/cineca-ai-4.3.0/work-dir/000002/000000_cineca-ai/work/sources/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp
ls -la "$F" 2>&1
[ -r "$F" ] || exit 0
sha256sum "$F"
echo "== righe del log 495-545"; sed -n '495,545p' "$F" | cat -n | sed 's/^ *\([0-9]*\)/\1/' | awk '{n=$1+494; $1=""; print n":"$0}'
echo "== costanti"; grep -n -E 'kWatchdogThreadSleepMillis *=|kHeartbeat' "$F"
echo "== ncclCommWatchdog"; L=$(grep -n 'void ProcessGroupNCCL::ncclCommWatchdog()' "$F" | cut -d: -f1); sed -n "${L},$((L+75))p" "$F" | awk -v s=$L '{print s+NR-1": "$0}'
echo "== workCleanupLoop"; L=$(grep -n 'void ProcessGroupNCCL::workCleanupLoop()' "$F" | cut -d: -f1); sed -n "${L},$((L+135))p" "$F" | awk -v s=$L '{print s+NR-1": "$0}'
