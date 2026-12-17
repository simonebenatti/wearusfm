#!/bin/bash
# Copia nel repo le prove del 17/12/2026 pomeriggio: il login di Leonardo accetta di nuovo la connessione ma chiude la sessione;
# stato dell'accesso e porte alle 17:37, avvisi CINECA (senza la voce che e' la pagina di una persona), estratto della
# diagnostica ssh, righe dell'attesa della coda dalle 17:30, uscita del controllo della riapertura, nuova versione dell'attesa e
# sua prova. Nessun certificato, nessun job di altri utenti. Il nome utente su Leonardo, per il controllo finale, si legge da
# un file locale fuori dal repo (~/wearusfm_local/utente_leonardo.txt) e non compare qui.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
G=/Users/simonebenatti/wearusfm_local/logs
R=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210/firma_20261217
mkdir -p "$R/strumenti"
cp "$L/stato_accesso_20261217_1737.txt" "$R/stato_accesso_20261217_1737.txt"
cp "$L/prova_porte_20261217_1737.txt" "$R/prova_porte_20261217_1737.txt"
python3 -I - "$L/cineca_ultimi_post_20261217_1737.json" "$R/avvisi_cineca_ultimi_20261217_1737.json" <<'EOF'
import json, sys
voci = json.load(open(sys.argv[1], encoding="utf-8"))
pulite = [v if "/staff/" not in v.get("link", "") else {"voce_omessa": "pagina del personale CINECA, non un avviso (nome di una persona)"}
          for v in voci]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(pulite, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("avvisi:", len(voci), "voci,", sum("voce_omessa" in v for v in pulite), "omesse")
EOF
python3 -I "$L/estrai_diagnosi_ssh_20261217.py" "$L/diagnosi_ssh_20261217_1737.err" "$L/diagnosi_ssh_20261217_1737.out" 255 \
  > "$R/diagnosi_ssh_20261217_1737_estratto.txt"
{ echo "# Righe dell'attesa della coda dal 17/12 alle 17:30 (stesso file: fino alle 17:44 aspetta_coda_vuota.py del 14/12, poi"
  echo "# aspetta_coda_vuota_20261217.py: prima versione dalle 17:44:59, versione corretta dopo la rilettura dalle 17:57). Il file"
  echo "# scrive solo i cambiamenti."
  awk '$1 > "2026-12-17" || ($1 == "2026-12-17" && $2 >= "17:30:00")' "$G/attesa_coda_vuota_20261214b.txt"; } > "$R/attesa_coda_vuota_righe_20261217_pomeriggio.txt"
{ echo "# Uscita del controllo della riapertura (aspetta_riapertura_20261217.py): codice 7, errore che non e' di rete."
  cat "$G/attesa_riapertura_login_20261217.txt"; } > "$R/attesa_riapertura_uscita_20261217.txt"
{ echo "# prova_aspetta_coda_vuota_20261217.py con ssh e avvisi finti (nessuna connessione), 17/12/2026 verso le 17:57, sulla"
  echo "# versione corretta dopo la rilettura:"
  cat "$L/prova_aspetta_coda_vuota_20261217.txt"; } > "$R/prova_aspetta_coda_vuota_20261217.txt"
cp -p "$L/aspetta_coda_vuota_20261217.py" "$L/prova_aspetta_coda_vuota_20261217.py" "$L/estrai_diagnosi_ssh_20261217.py" \
      "$L/salva_prove_attesa_20261217.sh" "$L/scrivi_rilettura_attesa_20261217.py" "$R/strumenti/"
grep -c . "$R/attesa_coda_vuota_righe_20261217_pomeriggio.txt"
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: controllo incompleto"; exit 1; fi
TROVATE=$(grep -n -i -e 'CNHPC' -e '@' -e "$U" -e 'SHA256:[A-Za-z0-9]' -e 'staff' "$R"/*_1737* "$R"/*pomeriggio*.txt \
  "$R"/attesa_riapertura_uscita_20261217.txt "$R"/prova_aspetta_coda_vuota_20261217.txt "$R"/rilettura_attesa_20261217.json \
  "$R"/strumenti/*20261217* || true)
if [ -n "$TROVATE" ]; then printf '%s\n' "$TROVATE" | cut -c1-240; else echo "controllo: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
