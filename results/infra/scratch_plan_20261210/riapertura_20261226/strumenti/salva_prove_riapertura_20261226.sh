#!/bin/bash
# Copia nel repo le prove della ripresa della catena firmata il 17/12/2026 (decisione 3 dello storage), sera del 26/12/2026:
# letture in sola lettura delle 21:05 (coda, job dell'utente dal 16/12 alle 19:00, quote, saldo), avvisi CINECA delle 21:06
# (elenco senza le pagine del personale; per i due avvisi su Leonardo solo date e conteggi, il testo non si copia), estratto
# del messaggio del giorno e nomi dei registri di pulizia, le due prove a secco di A (21:06 su login01, scaduta; 21:23 su
# login07, riuscita), confronto delle 39 righe delle voci con la prova del 16/12, coda prima dell'invio, comando, uscita del
# submitter, righe del ledger e stato del job 426432 alle 21:36.
# Pulizie: la radice dello scratch personale diventa $SCRATCH, la cartella di casa sul Mac diventa ~, la riga del saldo
# dell'altro account non si copia, gli avvisi di ssh sullo scambio di chiavi non si copiano. Nessun certificato, nessun job di
# altri utenti. Il nome utente su Leonardo, per il controllo finale, si legge da un file locale fuori dal repo.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
I=$L/riapertura_20261226
V=$L/avvisi_20261226
J=/Users/simonebenatti/wearusfm_local/jobs
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/riapertura_20261226
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: niente da fare"; exit 1; fi
mkdir -p "$R/strumenti"
SR="/leonardo_scratch/large/userexternal/$U"
PRE=$(printf 'CNHP%s' 'C')
pulisci() { sed -e "s#$SR#\$SCRATCH#g" -e "s#/Users/simonebenatti/#~/#g" | grep -v -e 'post-quantum' -e 'store now, decrypt later' -e 'openssh.com/pq' | grep -v "^$PRE"; }

# 1. letture delle 21:05
{ echo "# letture_firma_20261217.sh (sola lettura) eseguita dal Mac alle 21:05 del 26/12/2026: bash sshl.sh 'bash -s' < letture_firma_20261217.sh."
  echo "# Tolta la riga del saldo di un altro account (non del progetto)."
  pulisci < "$I/letture_firma_2112.txt"; } > "$R/letture_20261226_2105.txt"

# 2. avvisi CINECA delle 21:06
python3 -I - "$V/elenco.json" "$R/avvisi_cineca_ultimi_20261226_2106.json" <<'EOF'
import json, sys
voci = json.load(open(sys.argv[1], encoding="utf-8"))
pulite = [v if "/staff/" not in v.get("link", "") else {"voce_omessa": "pagina del personale CINECA, non un avviso (nome di una persona)"}
          for v in voci]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(pulite, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("avvisi:", len(voci), "voci,", sum("voce_omessa" in v for v in pulite), "omesse")
EOF
python3 -I - "$V/riapertura.json" "$V/efgw_22.json" "$R/avvisi_leonardo_controllo_20261226.txt" <<'EOF'
import html, json, re, sys
righe = ["# I due avvisi CINECA che parlano di Leonardo dopo il 18/12, letti alle 21:06 del 26/12/2026 dall'elenco pubblico del sito",
         "# CINECA HPC (API WordPress, ricerca per slug). Solo titolo, date, collegamento e numero di parole: il testo non e' copiato."]
for p in sys.argv[1:3]:
    voci = json.load(open(p, encoding="utf-8"))
    assert len(voci) == 1, len(voci)
    v = voci[0]
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", v["content"]["rendered"]))).strip()
    righe += [f"titolo: {html.unescape(v['title']['rendered'])}", f"collegamento: {v['link']}",
              f"pubblicato (UTC): {v['date_gmt']} | modificato (UTC): {v['modified_gmt']} | parole: {len(t.split())}"]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write("\n".join(righe) + "\n")
print("\n".join(righe[2:]))
EOF

# 3. messaggio del giorno (solo le righe sulla pulizia, sulla versione di SLURM e gli avvisi) e nomi dei registri di pulizia
{ echo "# Estratto del messaggio del giorno del nodo di login (letto alle 21:06:38 del 26/12/2026 su login07) e nomi dei registri"
  echo "# CLEAN_* nella cartella di casa su Leonardo (solo data del file e nome). Il resto del messaggio non e' copiato."
  grep -e 'SLURM' -e 'automatic cleaning' -e 'older than 40 days' -e 'queue wait times' -e 'expected on Leonardo' -e 'backup service' "$I/motd_clean_2108.txt" | sed -e $'s/\033\\[[0-9;]*m//g' -e 's/^[* ]*//' -e 's/[* ]*$//'
  echo "## CLEAN_* (data del file e nome)"
  grep '/CLEAN_' "$I/motd_clean_2108.txt" | awk '{n = $2; sub(/.*\//, "", n); print $1, n}'; } > "$R/motd_estratto_e_clean_20261226_2106.txt"

# 4. prove a secco di A
{ echo "# Prova a secco di A sul nodo di login (sola lettura, solo metadati), 26/12/2026: bash sshl.sh 'ARCHIVE_MODE=dry-run timeout 900 bash -s'"
  echo "# < scripts/slurm/archive_scratch_to_work.sbatch. PRIMO TENTATIVO: partito alle 21:06:55 su login01, fermato da timeout 900 (codice 124)"
  echo "# dopo la prima delle 39 voci. Lo script letto da stdin e' quello firmato (sha256 b468209f...)."
  pulisci < "$I/dryrun_A_2109.txt"
  echo "# uscita del comando ssh e fine del file (dal file degli errori, senza gli avvisi di ssh):"
  pulisci < "$I/dryrun_A_2109.err"; } > "$R/dryrun_login_A_20261226_2106_login01_scaduta.txt"
{ echo "# Prova a secco di A sul nodo di login (sola lettura, solo metadati), 26/12/2026, SECONDO TENTATIVO (dopo la scadenza del primo):"
  echo "# bash sshl.sh 'ARCHIVE_MODE=dry-run timeout 900 bash -s' < scripts/slurm/archive_scratch_to_work.sbatch, su login07."
  pulisci < "$I/dryrun_A_2b.txt"
  echo "# inizio, uscita e fine dal Mac (dal file degli errori, senza gli avvisi di ssh):"
  pulisci < "$I/dryrun_A_2b.err"; } > "$R/dryrun_login_A_20261226_2123_login07.txt"
{ echo "# Confronto delle righe 'voce ...' della prova a secco del 16/12 alle 19:21 (archivio_20261216/dryrun_login_A_20261216_soglia60.txt)"
  echo "# con quelle della prova del 26/12 alle 21:23 (dryrun_login_A_20261226_2123_login07.txt), con diff."
  echo "righe del 16/12: $(grep -c '^voce ' "$W/results/infra/scratch_plan_20261210/archivio_20261216/dryrun_login_A_20261216_soglia60.txt")"
  echo "righe del 26/12: $(grep -c '^voce ' "$I/dryrun_A_2b.txt")"
  if diff <(grep '^voce ' "$W/results/infra/scratch_plan_20261210/archivio_20261216/dryrun_login_A_20261216_soglia60.txt") <(grep '^voce ' "$I/dryrun_A_2b.txt") > /dev/null; then
    echo "esito: identiche (diff senza differenze)"; else echo "esito: DIVERSE"; fi; } > "$R/confronto_voci_A_20261216_20261226.txt"

# 5. coda prima dell'invio, comando, uscita del submitter, ledger, stato del job
{ echo "# coda_utente_remoto.sh (sola lettura) eseguita alle 21:33 del 26/12/2026, subito prima dell'invio di A: conteggi per stato, nomi solo"
  echo "# per la linea 3 (CONTRAST-) e per la campagna degli scambi (STORAGE-RESTORE)."
  pulisci < "$I/coda_prima_invio_A.txt"; } > "$R/coda_prima_invio_A_20261226_2133.txt"
pulisci < "$I/comandi_stampati_2110.txt" > "$R/comandi_stampati_20261226_2110.txt"
pulisci < "$I/comando_invio_A_a1.txt" > "$R/comando_invio_A_a1_20261226.txt"
{ echo "# Uscita del submitter comune per STORAGE-ARCHIVE-20261216-a1 (26/12/2026, 21:34:21), senza gli avvisi di ssh:"
  pulisci < "$I/invio_A_a1.txt"
  echo "# Righe del ledger comune (~/wearusfm_local/jobs/ledger.tsv) per questo ID:"
  grep -F 'STORAGE-ARCHIVE-20261216-a1' "$J/ledger.tsv" | pulisci; } > "$R/invio_A_a1_20261226.txt"
pulisci < "$I/stato_job_426432_a.txt" > "$R/stato_job_426432_20261226_2136.txt"
C=$L/verifica_20261226/certificato_validita.txt
{ echo "# Validita' del certificato ssh nell'agente sul Mac (ssh-keygen -L), letta alle $(stat -f '%Sm' -t '%H:%M:%S' "$C") del 26/12/2026:"
  echo "# solo la riga dell'intervallo; seriale, principali e chiave non si copiano."
  grep -E '^[[:space:]]*Valid:' "$C" | sed 's/^[[:space:]]*//'; } > "$R/certificato_validita_20261226.txt"
{ echo "# Attesa della coda vuota del 18/12 (aspetta_coda_vuota_20261217.py, attivita' b87uhh2uq): dalla riga dell'ultimo avvio alla fine"
  echo "# del file ~/wearusfm_local/logs/attesa_coda_vuota_20261214b.txt, letta il 26/12/2026 (file modificato l'ultima volta il"
  echo "# $(stat -f '%Sm' -t '%d/%m alle %H:%M:%S' /Users/simonebenatti/wearusfm_local/logs/attesa_coda_vuota_20261214b.txt))."
  N=$(grep -n 'avviata (versione del 17/12)' /Users/simonebenatti/wearusfm_local/logs/attesa_coda_vuota_20261214b.txt | tail -n 1 | cut -d: -f1)
  sed -n "${N},\$p" /Users/simonebenatti/wearusfm_local/logs/attesa_coda_vuota_20261214b.txt | pulisci; } > "$R/attesa_coda_vuota_righe_20261218_20261226.txt"

# 6. sha256 degli script firmati e degli strumenti usati, con le copie gia' nel repo
{ echo "# sha256 degli script firmati (A e B) e degli strumenti usati il 26/12/2026, con le copie gia' nel repo"
  shasum -a 256 "$W/scripts/slurm/archive_scratch_to_work.sbatch" "$W/scripts/slurm/archive_stale_arrays_to_fast.sbatch" \
    "$L/sshl.sh" "$W/results/infra/scratch_plan_20261210/attesa_20261212/strumenti/sshl.sh" \
    "$L/letture_firma_20261217.sh" "$W/results/infra/scratch_plan_20261210/firma_20261217/strumenti/letture_firma_20261217.sh" \
    "$L/coda_utente_remoto.sh" "$W/results/infra/scratch_plan_20261210/stato_20261214/strumenti/coda_utente_remoto.sh" \
    "$L/leggi_avviso_20261218_sera.py" "$W/results/infra/scratch_plan_20261210/attesa_20261218_sera/strumenti/leggi_avviso_20261218_sera.py" \
    "$L/aspetta_esito_job.py" "$W/results/infra/scratch_plan_20261210/attesa_20261212/strumenti/aspetta_esito_job.py" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"; } > "$R/sha256_script_e_strumenti_20261226.txt"
cp -p "$L/salva_prove_riapertura_20261226.sh" "$R/strumenti/"
if [ -f "$L/scrivi_rilettura_riapertura_20261226.py" ]; then cp -p "$L/scrivi_rilettura_riapertura_20261226.py" "$R/strumenti/"; fi

# 7. controlli di riservatezza (modelli costruiti senza le stringhe letterali; per gli indirizzi si cerca la chiocciola fra
#    due caratteri di un indirizzo, cosi' i marcatori @@ delle letture non contano)
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' -e 'userexternal' "$R"/*.txt "$R"/*.json "$R"/*.md 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
cat "$R/confronto_voci_A_20261216_20261226.txt"
ls -l "$R" "$R/strumenti"
