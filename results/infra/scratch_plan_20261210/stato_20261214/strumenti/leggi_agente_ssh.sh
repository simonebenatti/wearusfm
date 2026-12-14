#!/bin/bash
# Sola lettura locale (non contatta Leonardo): che cosa c'e' nell'agente ssh del Mac e se c'e' una connessione condivisa
# aperta verso Leonardo. Non stampa chiavi ne' certificati: di `ssh-add -l` tiene solo il numero di righe e, se l'agente
# e' vuoto, il messaggio. Uso: bash leggi_agente_ssh.sh
echo "# $(date '+%Y-%m-%d %H:%M:%S %Z') - letture locali sul Mac, nessun collegamento a Leonardo"
out=$(ssh-add -l 2>&1); rc=$?
echo "ssh-add -l: codice $rc"
if [ "$rc" -eq 0 ]; then
  echo "identita' nell'agente: $(printf '%s\n' "$out" | wc -l | tr -d ' ') (elenco non riportato)"
  echo "di cui certificati: $(ssh-add -L 2>/dev/null | grep -c -- '-cert-v01@openssh.com' || true)"
else
  echo "risposta: $out"
fi
chk=$(ssh -O check leonardo 2>&1); rc2=$?
echo "ssh -O check leonardo (chiede solo al socket locale di controllo): codice $rc2"
printf '%s\n' "$chk" | sed -e 's#/Users/[^ )]*/#<cartella dell'"'"'utente>/#g' -e 's/^/risposta: /'
