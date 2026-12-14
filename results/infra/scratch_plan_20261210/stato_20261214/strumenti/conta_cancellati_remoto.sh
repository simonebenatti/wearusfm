#!/bin/bash
# Lettura, in SOLA LETTURA: quanti job della partizione seriale risultano finiti, e in che stato, attorno al momento in cui
# il job di copia 66835079 e' stato cancellato (12/12/2026 alle 13:17). Gira sul nodo di login, passato su stdin:
#   bash sshl.sh 'bash -s' < conta_cancellati_remoto.sh > cancellati_<data>.txt
# Escono SOLO conteggi per stato e per minuto: nessun nome di job e nessun account. Attenzione: lo stato «CANCELLED by <numero>»
# porta l'identificativo numerico di chi ha cancellato; quelli diversi da 0 vanno tolti prima di pubblicare l'uscita.
# Non tocca le aree del progetto: usa un file temporaneo in /tmp del nodo di login e lo toglie alla fine.
# (Commento corretto dopo l'esecuzione del 14/12 alle 17:24; i comandi sono quelli eseguiti. L'intestazione di
# @@PARTITI_PER_MINUTO dice «fra le 13:10 e le 13:30» ma il filtro prende i job partiti fra le 13:00 e le 13:59.)
export LC_ALL=C
echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@STATI (job della partizione lrd_all_serial attivi fra le 13:10 e le 13:30 del 12/12, di tutti gli utenti visibili)"
sacct -a -r lrd_all_serial -S 2026-12-12T13:10:00 -E 2026-12-12T13:30:00 -X -n -P -o State,Start,End 2>&1 > /tmp/.cc_$$ || true
awk -F'|' '{print $1}' /tmp/.cc_$$ | sort | uniq -c
echo "@@CANCELLATI_DA_0_PER_MINUTO_DI_FINE"
awk -F'|' '$1 ~ /CANCELLED by 0/ {print substr($3,1,16)}' /tmp/.cc_$$ | sort | uniq -c
echo "@@PARTITI_PER_MINUTO (solo i job partiti fra le 13:10 e le 13:30)"
awk -F'|' 'substr($2,1,13) == "2026-12-12T13" {print substr($2,1,16)}' /tmp/.cc_$$ | sort | uniq -c | head -n 25
echo "@@RIGHE"
wc -l < /tmp/.cc_$$
rm -f /tmp/.cc_$$
echo "@@END"
