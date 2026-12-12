#!/bin/bash
# ssh verso il login di Leonardo per la sequenza firmata l'11/12/2026.
#   BatchMode=yes              nessuna domanda, nessuna password
#   ProxyCommand=none          non avvia `step ssh login` (il certificato deve essere gia' nell'agente)
#   ControlMaster=no           non lascia connessioni condivise aperte
#   StrictHostKeyChecking=yes  una chiave dell'host nuova o cambiata NON viene accettata: la connessione fallisce
# Uso: bash sshl.sh '<comando remoto>'   (lo stdin viene passato cosi' com'e')
exec ssh -o BatchMode=yes -o ProxyCommand=none -o ControlMaster=no -o StrictHostKeyChecking=yes -o ConnectTimeout=30 leonardo "$@"
