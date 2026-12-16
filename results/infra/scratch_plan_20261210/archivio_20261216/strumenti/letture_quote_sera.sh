#!/bin/bash
# Sola lettura: quote di progetto di $WORK e di $FAST (identificativo di progetto letto dalla cartella di FAST).
echo "# $(date '+%Y-%m-%d %H:%M:%S %Z') $(hostname)"
riga=$(timeout 30 lfs project -d /leonardo_scratch/fast/IscrB_WearUsFM 2>&1)
echo "## lfs project -d FAST: $riga"
pid=$(printf '%s\n' "$riga" | awk 'NR == 1 { print $1 }')
echo "## quota FAST (progetto $pid)"
case "$pid" in ''|*[!0-9]*) echo "identificativo non numerico: niente lettura della quota" ;; *) timeout 30 lfs quota -p "$pid" /leonardo_scratch/fast 2>&1 | tail -n 2 ;; esac
echo "## quota WORK (progetto 20147512)"
timeout 30 lfs quota -p 20147512 /leonardo_work 2>&1 | tail -n 2
