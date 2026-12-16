#!/bin/bash
# Lettura di SOLA LETTURA (16/12/2026): i file alla radice dello SCRATCH dell'utente con le loro date, per vedere se quelli
# che il 04/12 avevano gia' piu' di 40 giorni dall'ultimo accesso esistono ancora. Solo metadati: nessun file viene aperto.
# I nomi possono non riguardare il progetto: l'uscita grezza resta sul Mac, nel repo vanno solo conteggi e date.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## 1) file alla radice dello SCRATCH dell'utente: accesso, modifica, cambio di stato, byte, nome"
find "$S" -mindepth 1 -maxdepth 1 -type f -printf '%AY-%Am-%Ad\t%TY-%Tm-%Td\t%CY-%Cm-%Cd\t%s\t%f\n' 2>/dev/null | sort
echo "## 2) quanti di quei file hanno l'ultimo accesso piu' vecchio di 40 giorni (prima del 2026-11-06)"
find "$S" -mindepth 1 -maxdepth 1 -type f ! -newerat '2026-11-06 00:00:00' -printf '%AY-%Am-%Ad\n' 2>/dev/null | sort | uniq -c
echo "## 3) messaggio del giorno: righe che parlano della pulizia"
grep -i -n -E 'clean|40 days|scratch' /etc/motd 2>/dev/null | cut -c1-200
echo "## 4) file CLEAN_* nella HOME: nome e data di modifica"
ls -l --time-style=long-iso "$HOME"/CLEAN_* 2>&1 | awk '{print $6, $7, $NF}' | sed "s#$HOME/##"
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
