#!/bin/bash
# Sola lettura: versione di torch e intestazione del watchdog NCCL; campo Suspended del job; eventi e avvio del nodo lrdn0146.
export LC_ALL=C
echo "# host $(hostname) data $(date '+%Y-%m-%d %H:%M:%S %Z')"
E=/leonardo/prod/opt/libraries/cineca-ai/4.3.0/none/cineca-ai-env/lib/python3.11/site-packages/torch
echo "## versione torch"; cat $E/version.py 2>&1 | head -12
echo "## costanti del watchdog nell'intestazione installata"
grep -n -E 'kWatchdogThreadSleepMillis|kProcessGroupNCCLDefaultTimeout|heartbeatTimeoutInSec|TORCH_NCCL_(ENABLE_MONITORING|HEARTBEAT|DUMP|DESYNC|ASYNC|BLOCKING)' $E/include/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp 2>&1 | cut -c1-200
echo "## sorgente di build leggibile?"; ls -d /leonardo/prod/build/libraries/cineca-ai/4.3.0/none/BA_WORK 2>&1 | head -2
echo "## sacct: sospensioni e fine"; sacct -n -P -X -j 110748 -o JobID,State,ExitCode,DerivedExitCode,Suspended,ElapsedRaw,Reason%60,Comment%80 2>&1
echo "## nodo lrdn0146"; scontrol show node lrdn0146 2>&1 | grep -E 'State=|BootTime|SlurmdStartTime|Reason|Version|Partitions' | cut -c1-240
echo "## eventi del nodo dal 16/12"; sacctmgr -n -P show event nodes=lrdn0146 start=2026-12-16 format=NodeName,TimeStart,TimeEnd,State,Reason%80 2>&1 | head -20
echo "## fine"
