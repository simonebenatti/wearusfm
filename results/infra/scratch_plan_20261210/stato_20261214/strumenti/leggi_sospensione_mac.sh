#!/bin/bash
# Lettura LOCALE sul Mac, nessun contatto con Leonardo: eventi di sospensione e risveglio del 14/12/2026 fra le 17:30 e le
# 19:50, dal registro di `pmset`. Serve a spiegare il buco fra le 17:45 e le 19:28 nelle righe dell'attesa del job 67016708.
#   bash leggi_sospensione_mac.sh > sospensione_mac_20261214.txt
pmset -g log 2>/dev/null | grep -E "^2026-12-14 (17:[3-5]|18:|19:[0-4])" | grep -E " (Sleep|Wake|DarkWake)  " | cut -c1-150
