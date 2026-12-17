#!/bin/bash
# Prova, dal Mac, SOLO della connessione TCP alla porta 22 (nessun login, nessuna chiave inviata, nessuna sessione):
# i quattro indirizzi del login di Leonardo, il data mover e, per confronto, un servizio pubblico sulla porta 22.
# Uso:  bash prova_porte_20261217.sh > prova_porte_<data>.txt
echo "# Porte dal Mac, $(date '+%Y-%m-%d %H:%M:%S %Z') (solo connessione TCP, timeout 10 s)"
echo "## indirizzi di login.leonardo.cineca.it"
dig +short login.leonardo.cineca.it | sort
for ip in $(dig +short login.leonardo.cineca.it | sort); do
  if /usr/bin/nc -z -G 10 "$ip" 22 2>/dev/null; then echo "login $ip porta 22: ACCETTA"; else echo "login $ip porta 22: NON RISPONDE"; fi
done
if /usr/bin/nc -z -G 10 data.leonardo.cineca.it 22 2>/dev/null; then echo "data.leonardo.cineca.it porta 22: ACCETTA (solo TCP, nessuna sessione)"; else echo "data.leonardo.cineca.it porta 22: NON RISPONDE"; fi
if /usr/bin/nc -z -G 10 bitbucket.org 22 2>/dev/null; then echo "confronto, bitbucket.org porta 22: ACCETTA"; else echo "confronto, bitbucket.org porta 22: NON RISPONDE"; fi
echo "# fine, $(date '+%Y-%m-%d %H:%M:%S %Z')"
