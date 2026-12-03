#!/bin/bash
# Prova a secco, sul Mac, del job di sonda (leonardo/sonda_sacct_nodo_job.sbatch): nessuna connessione, nessun job.
# I comandi del cluster (sacct, scontrol, getent, hostname, timeout, module, date con i nanosecondi) sono finti e stanno in
# una cartella temporanea; il venv finto mette in testa al PATH il Python 3.11 del Mac. Ogni scenario cambia una cosa sola.
# Limite della prova: gira con bash 3.2 e gli strumenti BSD del Mac, non con bash 4.4 e gli strumenti GNU di Leonardo;
# prova la logica dello script, non la compatibilita'.
# Uso: bash prova_sonda_job.sh <cartella temporanea>
set -uo pipefail
TMP="$1"; HERE="$(cd "$(dirname "$0")" && pwd)"
case "$TMP" in /private/tmp/claude-501/*/scratchpad/?*) ;; *) echo "cartella temporanea non ammessa: $TMP"; exit 2;; esac
JOB="$HERE/../leonardo/sonda_sacct_nodo_job.sbatch"
BIN="$TMP/bin"
/bin/rm -rf "$TMP"; mkdir -p "$BIN" "$TMP/work/venv_wearusfm/bin" "$TMP/work_nd/venv_wearusfm/bin" "$TMP/work_py/venv_wearusfm/bin" "$TMP/pyrotto"

cat > "$BIN/sacct" <<'EOF'
#!/bin/bash
# sacct finto. SACCT_MODE: ok, altra, vuota, errore, lenta, ambiente e ambiente_altra (cambiano solo dopo l'attivazione del venv finto)
echo "ARGV: $*" >> "$SACCT_LOG"
GIUSTA="65366639|CONTRAST-CN-RESTART545-20261121|COMPLETED|0:0"
case "${SACCT_MODE:-ok}" in
  ok) echo "$GIUSTA";;
  altra) echo "65366639|CONTRAST-CN-RESTART545-20261121|FAILED|1:0";;
  vuota) ;;
  errore) echo "sacct: error: slurm_persist_conn_open_without_init: failed to open persistent connection to host:slurm-slurmdbd.userservices.svc.kube.local:6819: Connection timed out" >&2; exit 1;;
  lenta) exec sleep 33;;
  ambiente) if [ "${FAKE_VENV:-0}" = 1 ]; then echo "sacct: error while loading shared libraries: libslurmfull.so" >&2; exit 127; fi; echo "$GIUSTA";;
  ambiente_altra) if [ "${FAKE_VENV:-0}" = 1 ]; then echo "65366639|CONTRAST-CN-RESTART545-20261121|FAILED|1:0"; else echo "$GIUSTA"; fi;;
esac
EOF
cat > "$BIN/timeout" <<'EOF'
#!/bin/bash
# timeout finto: accetta "-k N" come quello vero, ferma il comando alla scadenza ed esce con 124
if [ "$1" = "-k" ]; then shift 2; fi
S="$1"; shift
/usr/bin/perl -e 'my $s = shift; my $p = fork(); if ($p == 0) { exec @ARGV; exit 127 } local $SIG{ALRM} = sub { kill "TERM", $p; waitpid($p, 0); exit 124 }; alarm $s; waitpid($p, 0); exit($? >> 8)' "$S" "$@"
EOF
cat > "$BIN/scontrol" <<'EOF'
#!/bin/bash
[ "${SCONTROL_MODE:-ok}" = muto ] && exit 1
printf 'AccountingStorageHost   = slurm-slurmdbd.userservices.svc.kube.local\nAccountingStoragePort   = 6819\nAccountingStorageType   = accounting_storage/slurmdbd\n'
EOF
cat > "$BIN/getent" <<'EOF'
#!/bin/bash
echo "10.0.248.17     $2"
EOF
cat > "$BIN/hostname" <<'EOF'
#!/bin/bash
echo "${FAKE_HOST:-lrdn0042.leonardo.local}"
EOF
cat > "$BIN/date" <<'EOF'
#!/bin/bash
# date del Mac non conosce %N: i nanosecondi li da' Python
if [ "${1:-}" = "+%s%N" ]; then /usr/bin/python3 -c 'import time; print(time.time_ns())'; else exec /bin/date "$@"; fi
EOF
cat > "$BIN/mktemp" <<'EOF'
#!/bin/bash
[ "${MKTEMP_MODE:-ok}" = fallisce ] && exit 1
exec /usr/bin/mktemp "$@"
EOF
printf '#!/bin/bash\nexit 127\n' > "$TMP/pyrotto/python3"
chmod +x "$BIN"/* "$TMP/pyrotto/python3"
printf 'export FAKE_VENV=1\nexport PATH="%s/.venvs/wearusfm-tok/bin:$PATH"\n' "$HOME" > "$TMP/work/venv_wearusfm/bin/activate"
printf 'export FAKE_VENV=1\necho "prompt: $VARIABILE_MAI_DEFINITA"\nexport PATH="%s/.venvs/wearusfm-tok/bin:$PATH"\n' "$HOME" > "$TMP/work_nd/venv_wearusfm/bin/activate"
printf 'export FAKE_VENV=1\nexport PATH="%s/pyrotto:$PATH"\n' "$TMP" > "$TMP/work_py/venv_wearusfm/bin/activate"
module() {
  echo "module $*" >> "$MODULE_LOG"
  if [ "${1:-}" = "-t" ]; then echo "profile/deeplrn"; echo "cineca-ai/4.3.0"; return 0; fi
  [ "${MODULE_FAIL:-0}" = "${1:-}" ] && return 1
  return 0
}
export -f module

echo "sintassi (bash -n): $(/bin/bash -n "$JOB" && echo ok)"
N_SCENARI=0
run() {  # $1 = nome dello scenario, il resto = variabili d'ambiente dello scenario
  local name="$1"; shift
  N_SCENARI=$((N_SCENARI + 1))
  export SACCT_LOG="$TMP/sacct_$name.log" MODULE_LOG="$TMP/module_$name.log"; : > "$SACCT_LOG"; : > "$MODULE_LOG"
  echo; echo "##### scenario: $name ($*)" | sed -E 's#/private/tmp/[^ )]*/sonda_job_secco/#<cartella temporanea>/#g'
  env PATH="$BIN:/usr/bin:/bin" WORK="$TMP/work" SLURM_JOB_ID=999001 SLURM_JOB_NAME=SONDA-SACCT-NODO-20261203 \
      SLURM_JOB_PARTITION=boost_usr_prod SLURM_JOB_QOS=boost_qos_dbg EXPECTED_SHA=0000000000000000000000000000000000000000 "$@" \
      /bin/bash "$JOB" 2>&1 | sed -E 's/millisecondi: [0-9]+/millisecondi: N/; s/secondi: [0-9.]+/secondi: N/; s#[0-9]{2}/[0-9]{2}/[0-9]{4} [0-9:]{8}#<data>#g; s#/Users/[^/]+#~#g; s#/private/tmp/[^ :]*/bin/#<finti>/#g; s#/private/tmp/[^ :]*/pyrotto/#<python rotto>/#g; s#/private/tmp/[^ :]*/work_nd/#<work finta>/#g; s#/private/tmp/[^ :]*/sonda_sacct_nodo_job.sbatch#sonda_sacct_nodo_job.sbatch#g'
  echo "uscita del job: ${PIPESTATUS[0]}; chiamate a sacct: $(grep -c . "$SACCT_LOG"); argomenti distinti: $(sort -u "$SACCT_LOG" | tr '\n' ';'); moduli: $(tr '\n' ';' < "$MODULE_LOG")"
}
run risposta_giusta SACCT_MODE=ok
run errore_di_rete SACCT_MODE=errore
run riga_diversa SACCT_MODE=altra
run risposta_vuota SACCT_MODE=vuota
run solo_ambiente_rotto SACCT_MODE=ambiente
run riga_diversa_solo_nel_venv SACCT_MODE=ambiente_altra
run moduli_non_caricati SACCT_MODE=ok MODULE_FAIL=load
run module_purge_fallisce SACCT_MODE=ok MODULE_FAIL=purge
run partizione_sbagliata SACCT_MODE=ok SLURM_JOB_PARTITION=lrd_all_serial
run nodo_non_di_calcolo SACCT_MODE=ok FAKE_HOST=login05.leonardo.local
run nodo_sbagliato_e_lettura_fallita SACCT_MODE=errore FAKE_HOST=login05.leonardo.local
run work_non_definita SACCT_MODE=ok WORK=
run activate_con_variabile_non_definita SACCT_MODE=ok WORK="$TMP/work_nd"
run python_non_parte SACCT_MODE=ok WORK="$TMP/work_py"
run mktemp_fallisce SACCT_MODE=ok MKTEMP_MODE=fallisce
run diagnostica_muta SACCT_MODE=ok SCONTROL_MODE=muto
if [ "${PROVA_LENTA:-1}" = 1 ]; then run nessuna_risposta_in_30_secondi SACCT_MODE=lenta; fi
mv "$BIN/sacct" "$BIN/sacct.assente"; run sacct_assente SACCT_MODE=ok; mv "$BIN/sacct.assente" "$BIN/sacct"
unset -f module; run funzione_module_assente SACCT_MODE=ok
echo; echo "scenari eseguiti: $N_SCENARI"
