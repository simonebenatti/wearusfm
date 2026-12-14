#!/bin/bash
# Lettura, in SOLA LETTURA, della coda dell'utente su Leonardo: serve a sapere se uno scambio della campagna
# infra_storage_20261210 si puo' inviare (la firma lo ammette solo con la coda vuota). Gira sul nodo di login, su stdin:
#   bash sshl.sh 'bash -s' < coda_utente_remoto.sh > coda_utente_<data>.txt
# Stampa il numero dei job attivi, per nome solo quelli della linea 3 (CONTRAST-) e di questa campagna (STORAGE-RESTORE),
# e degli altri solo il conteggio per stato: nessun altro nome esce.
# Non tocca le aree del progetto: usa un file temporaneo in /tmp del nodo di login e lo toglie alla fine.
# (Questa riga e la precedente sono state aggiunte dopo l'esecuzione del 14/12 alle 20:53; i comandi sono quelli eseguiti.)
export LC_ALL=C
echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@CODA_UTENTE"
squeue -u "$USER" -h -o '%i|%T|%r|%j' > /tmp/.cu_$$ 2>&1 || echo "squeue: errore"
echo "job attivi dell'utente: $(wc -l < /tmp/.cu_$$)"
grep -E '\|(CONTRAST-|STORAGE-RESTORE)' /tmp/.cu_$$ || true
echo "@@ALTRI (solo conteggio per stato)"
grep -v -E '\|(CONTRAST-|STORAGE-RESTORE)' /tmp/.cu_$$ | awk -F'|' '{print $2}' | sort | uniq -c
rm -f /tmp/.cu_$$
echo "@@END"
