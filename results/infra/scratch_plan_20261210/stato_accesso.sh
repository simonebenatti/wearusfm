#!/bin/bash
# Stato dell'accesso a Leonardo visto dal Mac, senza aprire nessuna sessione: prova solo se la porta 22 accetta una
# connessione TCP (nessun login, nessuna chiave accettata) e rilegge l'avviso CINECA del 09/12 e i risultati piu' recenti
# della ricerca del sito che nominano Leonardo. Nessun dato personale nelle richieste.
# Uso:  bash stato_accesso.sh > stato_accesso_AAAAMMGG.txt
set -u
echo "# Stato dell'accesso a Leonardo dal Mac, $(date '+%Y-%m-%d %H:%M:%S %Z')"
python3 - <<'EOF'
import socket
for host in ("login.leonardo.cineca.it", "data.leonardo.cineca.it"):
    try:
        with socket.create_connection((host, 22), timeout=10):
            print(f"{host} porta 22: ACCETTA la connessione")
    except OSError as e:
        print(f"{host} porta 22: NON RISPONDE entro 10 secondi ({type(e).__name__})")
EOF
echo "## avviso del 09/12 (data di pubblicazione e di ultima modifica scritte nella pagina, ora UTC)"
curl -sL --max-time 40 -A "Mozilla/5.0 (docs check)" \
  "https://www.hpc.cineca.it/newsletter/leonardo-g100-access-suspended-due-to-a-security-vulnerability/" \
  | grep -o -E '(article:published_time|article:modified_time)" content="[^"]+"' | head -n 2
echo "## ricerca del sito CINECA HPC, «Leonardo»: i primi risultati (tipo | titolo | indirizzo)"
curl -sL --max-time 40 -A "Mozilla/5.0 (docs check)" \
  "https://www.hpc.cineca.it/wp-json/wp/v2/search?search=Leonardo&per_page=8" \
  | python3 -c 'import json, sys
try:
    for v in json.load(sys.stdin):
        print(" ", v.get("subtype", "?"), "|", v.get("title", "?"), "|", v.get("url", "?"))
except Exception as e:
    print("  ricerca non leggibile:", type(e).__name__)'
