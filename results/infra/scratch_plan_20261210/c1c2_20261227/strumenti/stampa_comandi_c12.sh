#!/bin/bash
# Stampa i comandi di invio di C1/C2 (proposta results/infra/scratch_plan_20261210/c1c2_20261226/PROPOSTA_C1C2.md, sezioni 1-5,
# firmata da Simone il 27/12/2026 alle 16:30:26 con «Sì, firmo» alla domanda «Firmi C1/C2 come nella sezione 7 della proposta?»).
# Uso, dalla radice del worktree:
#   bash stampa_comandi_c12.sh <sha256 dell'elenco di emg2pose | -> <sha256 dell'elenco di emg2pose_pose | ->
# Con «-» la riga della copia corrispondente non si stampa: lo sha256 lo stampa il job di elenco (passo 4 della sezione 4).
# Ordine delle righe = ordine della sezione 4: elenco e copia di emg2pose, poi elenco e copia di emg2pose_pose.
# Lo script va a sbatch su stdin dal Mac, come per il job 106486: e' la copia estratta con `git show 64b17d0c:...`, e qui se ne
# ricontrolla lo sha256 prima di stampare. Le risorse sono quelle dell'intestazione #SBATCH dello script (lrd_all_serial, 2 CPU,
# 4G, 2 ore); sulla riga di sbatch solo --no-requeue e i parametri in --export.
# Il nome utente di Leonardo (nella radice su $SCRATCH) si legge da un file locale fuori dal repo.
# SOLO PER LA PROVA A SECCO: SSH_CMD (al posto del wrapper sshl.sh) e REGISTRO (cartella del registro di prova, al posto di
# quello comune).
set -euo pipefail
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt)
SCRIPT=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/c1c2_20261226/preserve_stale_processed_64b17d0c.sbatch
ATTESO=328f32b4203f6efb6fd694a9661a4672812a8b790defea071ddbad3e232bd8c4
SSH_CMD=${SSH_CMD:-bash /Users/simonebenatti/wearusfm_local/scratch_plan_20261210/sshl.sh}
REG=""
if [ -n "${REGISTRO:-}" ]; then REG="--registro $REGISTRO "; fi
[ $# -eq 2 ] || { echo "uso: stampa_comandi_c12.sh <sha256 emg2pose|-> <sha256 emg2pose_pose|->" >&2; exit 2; }
for s in "$1" "$2"; do
  [ "$s" = "-" ] || [[ "$s" =~ ^[0-9a-f]{64}$ ]] || { echo "ERRORE: sha256 non valido: $s" >&2; exit 2; }
done
got=$(shasum -a 256 "$SCRIPT" | cut -d' ' -f1)
[ "$got" = "$ATTESO" ] || { echo "ERRORE: sha256 dello script $got diverso da $ATTESO" >&2; exit 1; }
riga() { # id modo cartella [sha256 dell'elenco]
  local exp="ALL,MODE=$2,ROOT=/leonardo_scratch/large/userexternal/$U/data/processed/$3"
  exp="$exp,DEST=/leonardo_work/IscrB_WearUsFM/data/processed_exposed_from_scratch_20261226/$3"
  exp="$exp,CUTOFF=2026-11-28 00:00:00,MIN_FREE_GIB=60"
  if [ -n "${4:-}" ]; then exp="$exp,EXPECTED_LIST_SHA256=$4"; fi
  printf "python3 scripts/submit_job.py --ssh '%s' %s--id %s --agente claude --campagna infra_storage_c12_20261226 --gpu-ore 0 --script-stdin %s -- --no-requeue '%s'\n" \
    "$SSH_CMD" "$REG" "$1" "$SCRIPT" "--export=$exp"
}
riga STORAGE-C12-LIST-EMG-20261226-a1 list emg2pose
if [ "$1" != "-" ]; then riga STORAGE-C12-COPY-EMG-20261226-a1 copy emg2pose "$1"; fi
riga STORAGE-C12-LIST-POSE-20261226-a1 list emg2pose_pose
if [ "$2" != "-" ]; then riga STORAGE-C12-COPY-POSE-20261226-a1 copy emg2pose_pose "$2"; fi
