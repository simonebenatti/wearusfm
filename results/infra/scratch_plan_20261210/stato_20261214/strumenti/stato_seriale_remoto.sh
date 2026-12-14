#!/bin/bash
# Lettura, in SOLA LETTURA, dello stato della partizione seriale di Leonardo e del job di copia della campagna
# infra_storage_20261210. Gira sul nodo di login, passato su stdin:
#   bash sshl.sh 'bash -s -- <jobid>' < stato_seriale_remoto.sh > stato_seriale_<data>.txt
# Comandi usati: date, hostname, sinfo, scontrol show partition, squeue, sacctmgr show event, sacct. Nessuna scrittura,
# nessuna azione sui job. Della coda della partizione escono solo i conteggi per stato: nessun nome di job o di utente.
export LC_ALL=C
J="${1:?manca il job id}"
case "$J" in *[!0-9]*|'') echo "job id non valido: $J"; exit 2 ;; esac
echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@NODI"
sinfo -p lrd_all_serial -N -h -o '%N|%T|%E|%H' 2>&1
echo "@@PARTIZIONE"
scontrol show partition lrd_all_serial 2>&1 | grep -E 'PartitionName|State=|TotalCPUs|MaxTime' | sed 's/^ *//'
echo "@@CODA_PARTIZIONE"
squeue -p lrd_all_serial -h -o '%T' 2>&1 | sort | uniq -c
echo "@@EVENTI"
sacctmgr -n -P show event Nodes=login08,login13 Start=2026-12-11T00:00:00 Format=NodeName,Start,End,State,Reason 2>&1 | tail -n 40
echo "@@JOB"
sacct -j "$J" -X -P -o JobID,JobName%60,State,ExitCode,DerivedExitCode,Reason,Eligible,Start,End,Elapsed,NodeList,Partition,QOS,AllocTRES 2>&1
echo "@@UTENTE"
echo "job attivi dell'utente: $(squeue -u "$USER" -h -o '%i' | wc -l)"
echo "@@END"
