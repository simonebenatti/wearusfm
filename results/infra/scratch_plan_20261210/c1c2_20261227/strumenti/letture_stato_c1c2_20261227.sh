#!/bin/bash
# Letture in SOLA LETTURA per il passo 1 di C1/C2 (proposta c1c2_20261226/PROPOSTA_C1C2.md, sezione 4; firmata da Simone il
# 27/12/2026 alle 16:30:26): coda dell'utente, quota di $WORK calcolata come la calcola lo script (free_kb), cartella $WORK/data,
# destinazione, archivio della linea 3 su $WORK (doppio conteggio della soglia, sezione 1).
# Non legge nulla su $SCRATCH. Gira sul nodo di login, su stdin:
#   bash sshl.sh 'bash -s' < letture_stato_c1c2_20261227.sh > letture_stato_<ora>.txt
# Per nome stampa solo i job di questo progetto che servono alla decisione (CONTRAST-, STORAGE-, SCRATCH-PRESERVE-, DELTA-,
# CE19-); degli altri solo il conteggio per stato. Usa un file temporaneo in /tmp del nodo di login e lo toglie alla fine.
export LC_ALL=C
W=/leonardo_work/IscrB_WearUsFM
SEL='\|(CONTRAST-|STORAGE-|SCRATCH-PRESERVE-|DELTA-|CE19-)'
echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@CODA_UTENTE"
squeue -u "$USER" -h -o '%i|%T|%r|%j|%l' > /tmp/.cu_$$ 2>&1 || echo "squeue: errore"
echo "job attivi dell'utente: $(wc -l < /tmp/.cu_$$)"
grep -E "$SEL" /tmp/.cu_$$ || true
echo "@@ALTRI (solo conteggio per stato)"
grep -v -E "$SEL" /tmp/.cu_$$ | awk -F'|' '{print $2}' | sort | uniq -c
rm -f /tmp/.cu_$$
echo "@@QUOTA_WORK (come free_kb dello script)"
pid=$(lfs project -d $W | awk '{print $1}')
echo "progetto $pid"
timeout 30 lfs quota -q -p "$pid" $W | tr '\n' ' ' | awk '{for (i = 1; i < NF; i++) if ($i ~ /^[0-9]+\*?$/) {u = $i; q = $(i + 1); break}
  gsub(/\*/, "", u); print "usati kB " u " quota kB " q " liberi kB " q - u}'
echo "@@CARTELLE"
stat -c '%F %n' $W/data
D=$W/data/processed_exposed_from_scratch_20261226
if [ -e "$D" ] || [ -L "$D" ]; then echo "destinazione ESISTE"; ls -la "$D"; else echo "destinazione assente"; fi
echo "@@ARCHIVIO_LINEA3 (kB)"
du -sk $W/wearusfm_runs/archive/contrastive-extension-20261216 2>&1
echo "@@END"
