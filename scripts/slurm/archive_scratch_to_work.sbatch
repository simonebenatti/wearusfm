#!/bin/bash
#SBATCH -A IscrB_WearUsFM
#SBATCH -p lrd_all_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH -J archive_scratch_to_work
#SBATCH -o /leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/archive_scratch_to_work_%j.out
#SBATCH -e /leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/archive_scratch_to_work_%j.out

# Copia d'archivio verificata, da $SCRATCH a $WORK, di cio' che oggi esiste SOLO in $SCRATCH e non si rifa' senza budget
# GPU o non si rigenera identico (decisione 3 del piano storage; proposta definitiva del 16/12/2026 in
# results/infra/scratch_plan_20261210/archivio_20261216/). Motivo: la guida CINECA cancella da $SCRATCH i file non usati
# da 40 giorni e sanziona l'uso di `touch` o di metodi simili per allungare la conservazione: cio' che serve deve stare su
# un'area permanente.
#
# E' una COPIA, non uno spostamento: nessun link, nessuno scambio, nessun percorso esistente cambia. La sorgente su
# $SCRATCH non viene mai rinominata, modificata o rimossa; i file gia' presenti su $WORK non vengono modificati (quelli
# usati come gemelli vengono solo letti); sui dati veri lo script non cancella nulla (gli unici `rm` stanno nell'autotest
# e agiscono solo nella sua cartella finta); niente `touch`. Effetto inevitabile della copia: i file SCELTI vengono letti,
# e su $SCRATCH il loro ultimo accesso diventa la data del job. Dei file non scelti si leggono solo i metadati.
#
# Archivio: $WORK/wearusfm_runs/archivio_scratch_20261216/, con gli stessi percorsi che i file hanno sotto $SCRATCH (per
# rimettere un file al suo posto basta cambiare il prefisso). Ricevute e manifest: $WORK/wearusfm_runs/results/
# storage_archive_20261216/.
#
# Elenco CHIUSO (ALL_SPECS), nell'ordine di priorita': voce | cartella sotto $SCRATCH | regola | file | byte attesi (letture
# del 16/12/2026, solo metadati). Regole: `contorno` = ogni file tranne gli array `data_int16.npy` e `pose_200hz_f16.npy`
# e tranne il file unico `pose_stats.json` in cima a emg2pose_pose; `tutti` = ogni file; `scelti` = ogni file che non finisce
# in `.pt`, piu' i `.pt` di KEEP_PT (selezione di GPT coordinamento, 8a9c99ba, con i due facoltativi di w1cat_1510). Se la
# sorgente non ha piu' i file attesi (tolti dalla pulizia) o ne ha di nuovi (un job ci ha scritto) lo script si ferma
# prima di copiare e serve una decisione. In piu' un file unico (UNIQUE_*): `pose_stats.json`, ingresso congelato della
# linea 3, con byte e sha256 fissati.
#
# Gemelli: un `.pt` scelto con byte e sha256 uguali a una delle sette copie d'archivio gia' su $WORK (TWIN_ARCHIVE) NON si
# copia, e la ricevuta dice a quale file su $WORK e' uguale. Una copia d'archivio vale come gemello solo se e' un file
# regolare (non un link), ha i byte attesi e la sua cartella sta fisicamente sotto $WORK e non dentro $SCRATCH. Doppi: un
# `.pt` scelto con byte e sha256 uguali a un altro `.pt` scelto della stessa voce (il primo in ordine di percorso, che si
# copia) non si copia una seconda volta, e la ricevuta dice di quale e' uguale. TWIN_CANDIDATES (undici file con gli
# stessi byte di una copia d'archivio) serve solo alle stime del dry-run.
#
# Spazio: dopo OGNI voce nella quota di progetto di $WORK devono restare almeno MIN_FREE_KB (60 GiB: i 40 di margine dello
# storage, i 15 riservati alle continuazioni della linea 3 e i 5 della valutazione a 19.618; testo di Simone del 16/12,
# documenti di GPT d4972eeb e 1abef094). Le voci si copiano nell'ordine dell'elenco; davanti
# alla prima che non sta sopra la soglia il job si ferma con il codice 5, senza copie parziali. Le voci gia' archiviate
# restano valide e un tentativo successivo riparte da quella.
#
# Due modi piu' l'autotest, scelti con ARCHIVE_MODE:
#   dry-run (predefinito): solo metadati (stat, find), nessun file aperto, nessuna scrittura. Stato di ogni voce, file e
#          byte attesi, gemelli possibili, quota con lo spazio che resterebbe dopo ogni voce, job dello storage attivi.
#   copy:  1) controlli iniziali come il dry-run; se una voce e' rifiutata non parte nulla;
#          2) cancello: rifiuta (codice 3) se un altro job dello storage e' in esecuzione o se la coda non risponde;
#          3) quota: se e' gia' sotto la soglia si ferma (codice 5) senza leggere nessun file;
#          4) il file unico, per primo (pochi kB, non rigenerabile): sha256 della sorgente uguale a quello fissato, copia
#             in un file NUOVO, sha256 della copia uguale, ricevuta;
#          5) una voce per volta, nell'ordine dell'elenco: fotografia (elenco con i byte dei file scelti, albero delle
#             cartelle, sha256 di OGNI file scelto); gemelli e doppi (alla prima voce con dei .pt si calcola una volta lo
#             sha256 delle copie d'archivio); quota riletta e soglia ricontrollata con i byte esatti (se non regge:
#             codice 5); copia in una cartella provvisoria ACCANTO alla destinazione (`<cartella>.__in_copia_20261216`),
#             file per file con `cp -p`; poi le verifiche: nella copia solo file regolari e cartelle, stesso elenco e
#             stessi byte, stesso albero, stesso sha256 per OGNI file copiato; i file scelti della sorgente vengono
#             riletti per intero DOPO la copia (elenco, albero, sha256) e devono coincidere con la fotografia; le copie
#             d'archivio usate come gemelli vengono rilette e devono avere ancora lo stesso sha256. Solo allora i
#             manifest prendono il nome definitivo, la cartella provvisoria prende il nome definitivo (una rinomina) e
#             si scrive la ricevuta.
#          Una cartella con il nome definitivo esiste nell'archivio solo se e' stata verificata per intero.
# Un controllo fallito ferma il job con un codice diverso da zero e lascia tutto dov'e' per l'ispezione (anche la
# cartella provvisoria): nessun retry automatico, serve una nuova decisione, e finche' quella cartella provvisoria resta
# li' un nuovo tentativo si rifiuta. Le voci gia' archiviate restano valide e un nuovo tentativo non le ricopia.
# Ricevute e manifest definitivi si creano solo se non esistono (mai sovrascritti). Ogni creazione e' preceduta dal
# controllo che la destinazione non esista: resta l'istante fra il controllo e l'operazione.
#
# Prima di toccare i dati veri, `copy` riesegue questo stesso file con ARCHIVE_MODE=selftest: l'intera sequenza (copia,
# verifiche, alterazioni che devono essere scoperte, cancelli, quota, interruzioni) gira in una cartella finta sotto
# $TMPDIR (sotto /tmp se TMPDIR manca, non esiste o sta nelle aree vere) con gli strumenti del nodo; se un solo
# controllo fallisce il job esce con 4.
#
# Altre variabili:
#   ARCHIVE_ITEMS=nome1:nome2        sottoinsieme dell'elenco chiuso (nomi delle voci e `pose_stats.json`), separati da
#                                    due punti (o da virgole, ma NON con `sbatch --export`, dove la virgola separa le
#                                    variabili). Predefinito: tutte le voci e il file unico.
#   EXPECTED_SCRIPT_SHA256=<sha256>  sha256 del file approvato. OBBLIGATORIO per copy: il job calcola lo sha256 del file
#                                    che sta eseguendo e, se e' diverso, esce con 2 senza fare nulla.
#   EXPECTED_SHA=<commit>            commit del repo da cui viene lo script: finisce nel log e nelle ricevute.
# Codici d'uscita: 0 riuscito (tutte le voci scelte archiviate); 1 controllo fallito; 2 uso non valido (anche: sha256
# dello script diverso dall'atteso, copy con lo script letto da stdin, copy sui dati veri fuori da un job SLURM); 3
# rifiutato dal cancello dei job (nulla e' cambiato); 4 autotest fallito o impossibile (nulla e' cambiato); 5 fermato
# dalla soglia dello spazio (le voci prima di quella sono archiviate e verificate, nessuna copia parziale). Altri codici
# (137, 143, ...): job interrotto dal sistema; si leggono il log e lo stato delle voci con il dry-run.
#
# Uso (dal Mac, con il submitter comune; lo script va a sbatch su stdin):
#   python3 scripts/submit_job.py --id <ID> --agente claude --campagna infra_storage_archive_20261216 --gpu-ore 0 \
#     --script-stdin scripts/slurm/archive_scratch_to_work.sbatch -- --partition=lrd_all_serial --nodes=1 --ntasks=1 \
#     --cpus-per-task=2 --mem=4G --time=03:00:00 --no-requeue \
#     --export=ALL,ARCHIVE_MODE=copy,EXPECTED_SCRIPT_SHA256=<sha256 del file>,EXPECTED_SHA=<commit>
# I comandi completi li stampa results/infra/scratch_plan_20261210/archivio_20261216/stampa_comandi.sh.
# Prova locale (anche sul Mac):  ARCHIVE_MODE=selftest bash scripts/slurm/archive_scratch_to_work.sbatch

set -uo pipefail
export LC_ALL=C

MODE="${ARCHIVE_MODE:-dry-run}"
case "$MODE" in dry-run|copy|selftest) ;; *) echo "ARCHIVE_MODE non valido: $MODE"; exit 2 ;; esac

RUNS_REL="wearusfm_runs/runs"
# Elenco chiuso, nell'ordine di priorita': voce | cartella sotto SCRATCH (la stessa sotto l'archivio) | regola | file | byte.
# Letture del 16/12/2026 (17:19-17:30, solo metadati): 39 voci, 81.896 file, 61.154.001.207 byte.
ALL_SPECS=(
  "contorno_emg2pose_pose|data/processed/emg2pose_pose|contorno|50506|460124280"
  "contorno_emg2pose|data/processed/emg2pose|contorno|25829|458879909"
  "contorno_emg2qwerty|data/processed/emg2qwerty|contorno|3419|517078584"
  "contorno_hyser|data/processed/hyser|contorno|325|63643093"
  "contorno_ninapro_db3|data/processed/ninapro_db3|contorno|23|1750054"
  "contorno_ninapro_db4|data/processed/ninapro_db4|contorno|25|1747898"
  "contorno_ninapro_db8|data/processed/ninapro_db8|contorno|33|2106747"
  "contorno_ninapro_db2|data/processed/ninapro_db2|contorno|80|6485195"
  "contorno_ninapro_db6|data/processed/ninapro_db6|contorno|200|8834448"
  "contorno_ninapro_db7|data/processed/ninapro_db7|contorno|44|2959391"
  "contorno_ninapro_db10|data/processed/ninapro_db10|contorno|90|39933738"
  "contorno_kaifosh|data/processed/kaifosh|contorno|100|2007093"
  "contorno_zhang2026|data/processed/zhang2026|contorno|734|2515983"
  "logs|wearusfm_runs/logs|tutti|6|516981"
  "pose_temponet_diag_20261123|wearusfm_runs/results/pose_temponet_diag_20261123|tutti|33|39659839"
  "rami_diagnostica_20261021|wearusfm_runs/rami_diagnostica_20261021|tutti|33|67798987"
  "baseline_td_20261023|wearusfm_runs/baseline_td_20261023|tutti|11|57561386"
  "pilot_posa|wearusfm_runs/runs/pilot_posa|scelti|38|2343439182"
  "consolidation_20261104|wearusfm_runs/runs/consolidation_20261104|scelti|14|1886559994"
  "scaling_300m_20261104|wearusfm_runs/runs/scaling_300m_20261104|scelti|40|18748962628"
  "scaling_49046_20261118|wearusfm_runs/runs/scaling_49046_20261118|scelti|24|18766025656"
  "tokenizer_20261103|wearusfm_runs/runs/tokenizer_20261103|scelti|36|4229262185"
  "logsquare_20261105|wearusfm_runs/runs/logsquare_20261105|scelti|12|1411103070"
  "pilot_obiettivi|wearusfm_runs/runs/pilot_obiettivi|scelti|56|5619107397"
  "w1arm|wearusfm_runs/runs/w1arm|scelti|38|3038952093"
  "step1_ab_0810|wearusfm_runs/runs/step1_ab_0810|scelti|24|1831026389"
  "sanity_0410|wearusfm_runs/runs/sanity_0410|scelti|4|510298159"
  "w1cal|wearusfm_runs/runs/w1cal|scelti|41|116223842"
  "infra1_ddp_1210|wearusfm_runs/runs/infra1_ddp_1210|scelti|3|257398"
  "pilot_obiettivi_collaudo|wearusfm_runs/runs/pilot_obiettivi_collaudo|scelti|10|2094398"
  "pilot_posa_collaudo|wearusfm_runs/runs/pilot_posa_collaudo|scelti|7|1105951"
  "rvq_diag_channel_0410|wearusfm_runs/runs/rvq_diag_channel_0410|scelti|3|454228"
  "step1_smoke_0710|wearusfm_runs/runs/step1_smoke_0710|scelti|3|177593"
  "w1_collaudo_0710|wearusfm_runs/runs/w1_collaudo_0710|scelti|3|454605"
  "w1_psd_0710|wearusfm_runs/runs/w1_psd_0710|scelti|3|455570"
  "w1arm_collaudo|wearusfm_runs/runs/w1arm_collaudo|scelti|10|2083607"
  "w1gd_1410|wearusfm_runs/runs/w1gd_1410|scelti|18|1798513"
  "w1pf_1510|wearusfm_runs/runs/w1pf_1510|scelti|9|1095120"
  "w1cat_1510|wearusfm_runs/runs/w1cat_1510|scelti|9|909460023"
)
# .pt che si copiano nelle voci con la regola `scelti` (percorso sotto wearusfm_runs/runs): i 52 della selezione di GPT
# coordinamento (results/infra/coordination_20261216/scenarios.json in 8a9c99ba) e i due facoltativi di w1cat_1510.
KEEP_PT=(
  "pilot_posa/PILOT-POSA-R3-B-30M-s0-20261028/checkpoint.pt"
  "pilot_posa/PILOT-POSA-R3-B19618-30M-s0-20261028/checkpoint_step0019618.pt"
  "pilot_posa/PILOT-POSA-R3C-ancore-30M-s0-e1/checkpoint_postdecay.pt"
  "pilot_posa/PILOT-POSA-R3C-ancore-30M-s0/checkpoint_postdecay.pt"
  "pilot_posa/PILOT-POSA-R3C-ancore-30M-s0/checkpoint_step0019618.pt"
  "consolidation_20261104/T100-G/checkpoint.pt"
  "consolidation_20261104/T100-G/checkpoint_postdecay.pt"
  "consolidation_20261104/T100-G/checkpoint_predecay.pt"
  "consolidation_20261104/T100-G/checkpoint_step0030000.pt"
  "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint.pt"
  "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt"
  "scaling_300m_20261104/T100-G-300M-5000/checkpoint.pt"
  "scaling_300m_20261104/T100-G-300M-5000/checkpoint_step0005000.pt"
  "scaling_49046_20261118/T100-G-300M-39237/checkpoint.pt"
  "scaling_49046_20261118/T100-G-300M-39237/checkpoint_predecay.pt"
  "scaling_49046_20261118/T100-G-300M-49046/checkpoint.pt"
  "scaling_49046_20261118/T100-G-300M-49046/checkpoint_postdecay.pt"
  "tokenizer_20261103/T100-G/checkpoint.pt"
  "tokenizer_20261103/T100-G/checkpoint_step0005000.pt"
  "tokenizer_20261103/T100-G/checkpoint_step0019618.pt"
  "tokenizer_20261103/T100-L/checkpoint.pt"
  "tokenizer_20261103/T100-L/checkpoint_step0005000.pt"
  "tokenizer_20261103/T100-L/checkpoint_step0019618.pt"
  "tokenizer_20261103/T25-L/checkpoint.pt"
  "tokenizer_20261103/T25-L/checkpoint_step0005000.pt"
  "tokenizer_20261103/T25-L/checkpoint_step0019618.pt"
  "logsquare_20261105/T100-LQ/checkpoint.pt"
  "logsquare_20261105/T100-LQ/checkpoint_step0005000.pt"
  "logsquare_20261105/T100-LQ/checkpoint_step0019618.pt"
  "pilot_obiettivi/PILOT-R0-A-30M-s0-e1/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R0-A-30M-s0/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R0-A-30M-s0/checkpoint_step0019618.pt"
  "pilot_obiettivi/PILOT-R1-targetA-30M-s0-e1/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R1-targetA-30M-s0/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R1-targetA-30M-s0/checkpoint_step0019618.pt"
  "pilot_obiettivi/PILOT-R2-regione-30M-s0-e1/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R2-regione-30M-s0/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R2-regione-30M-s0/checkpoint_step0019618.pt"
  "pilot_obiettivi/PILOT-R5-finestra150-30M-s0-e1/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R5-finestra150-30M-s0/checkpoint_postdecay.pt"
  "pilot_obiettivi/PILOT-R5-finestra150-30M-s0/checkpoint_step0019618.pt"
  "w1arm/W1ARM-A-30M-s0/checkpoint_postdecay.pt"
  "w1arm/W1ARM-A-30M-s1/checkpoint_postdecay.pt"
  "w1arm/W1ARM-JEPA-only-30M-s0/checkpoint.pt"
  "w1arm/W1ARM-JEPA-only-30M-s1/checkpoint.pt"
  "w1arm/W1ARM-ancore-only-30M-s0/checkpoint_postdecay.pt"
  "w1arm/W1ARM-ancore-only-30M-s1/checkpoint_postdecay.pt"
  "step1_ab_0810/A_seed0/checkpoint.pt"
  "step1_ab_0810/A_seed1/checkpoint.pt"
  "step1_ab_0810/B_seed0/checkpoint.pt"
  "step1_ab_0810/B_seed1/checkpoint.pt"
  "sanity_0410/checkpoint.pt"
  "w1cat_1510/w1cat-B/checkpoint_postdecay.pt"
  "w1cat_1510/w1cat-T/checkpoint_postdecay.pt"
)
# Copie d'archivio gia' su $WORK: percorso sotto $WORK | byte attesi.
TWIN_ARCHIVE=(
  "wearusfm_runs/results/consolidation_20261104/continuation/checkpoints/checkpoint_step0019618.pt|454381728"
  "wearusfm_runs/results/consolidation_20261104/continuation/checkpoints/checkpoint_step0030000.pt|454381728"
  "wearusfm_runs/results/consolidation_20261104/continuation/checkpoints/checkpoint_predecay.pt|454381728"
  "wearusfm_runs/results/consolidation_20261104/continuation/checkpoints/checkpoint_postdecay.pt|454381728"
  "wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_19618.pt|4673783740"
  "wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_39237.pt|4673783740"
  "wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_49046.pt|4673783740"
)
# Candidati gemelli: percorso sotto wearusfm_runs/runs | copia d'archivio a cui ci si aspetta che sia uguale (nome del
# file in TWIN_ARCHIVE; serve al dry-run e all'autotest: nel job vale lo sha256 di OGNI .pt scelto, confrontato con
# quello di TUTTE le copie d'archivio utilizzabili).
TWIN_CANDIDATES=(
  "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt|checkpoint_19618.pt"
  "scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint.pt|checkpoint_19618.pt"
  "scaling_49046_20261118/T100-G-300M-39237/checkpoint_predecay.pt|checkpoint_39237.pt"
  "scaling_49046_20261118/T100-G-300M-39237/checkpoint.pt|checkpoint_39237.pt"
  "scaling_49046_20261118/T100-G-300M-49046/checkpoint_postdecay.pt|checkpoint_49046.pt"
  "scaling_49046_20261118/T100-G-300M-49046/checkpoint.pt|checkpoint_49046.pt"
  "tokenizer_20261103/T100-G/checkpoint_step0019618.pt|checkpoint_step0019618.pt"
  "consolidation_20261104/T100-G/checkpoint_step0030000.pt|checkpoint_step0030000.pt"
  "consolidation_20261104/T100-G/checkpoint_predecay.pt|checkpoint_predecay.pt"
  "consolidation_20261104/T100-G/checkpoint_postdecay.pt|checkpoint_postdecay.pt"
  "consolidation_20261104/T100-G/checkpoint.pt|checkpoint_postdecay.pt"
)
# File unico: ingresso congelato delle celle CONTRAST-LONG della linea 3 (sha256 in docs/decisioni.md, voce di R3).
UNIQUE_NAME="pose_stats.json"
UNIQUE_REL="data/processed/emg2pose_pose/pose_stats.json"
UNIQUE_BYTES=7377
UNIQUE_SHA=757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e
UNIQUE_TAG="file_unico_pose_stats"

REAL_S_ROOT=/leonardo_scratch/large/userexternal/sbenatti
REAL_W_ROOT=/leonardo_work/IscrB_WearUsFM
ARCH_REL="wearusfm_runs/archivio_scratch_20261216"
OUT_REL="wearusfm_runs/results/storage_archive_20261216"
STAGE_SUFFIX=".__in_copia_20261216"
PROJECT_ID=20147512
MIN_FREE_KB=62914560    # 60 GiB in kB: spazio che deve restare libero nella quota di progetto di $WORK DOPO ogni voce
MAX_COPY_KB=73400320    # 70 GiB in kB: oltre, la stima dei tempi (57 GiB scelti, limite di tre ore) non vale
# Job dello storage che non devono girare insieme a questa copia (nomi dei job o ID logici del submitter).
CAMPAIGN_JOBS='^(STORAGE-ARCHIVE-|STORAGE-RESTORE-|SCRATCH-PRESERVE-|archive_runs_to_work|archive_scratch_to_work|restore_scratch_to_work|preserve_stale_processed)'

if command -v sha256sum >/dev/null 2>&1; then SHA_CMD="sha256sum"; else SHA_CMD="shasum -a 256"; fi
# GNU mv con -T non entra mai DENTRO una cartella che esiste gia'. Il mv di BSD non ha l'opzione: per questo la rinomina
# e' preceduta dal controllo che la destinazione non esista e seguita dal controllo dello stato finale.
if mv --version >/dev/null 2>&1; then MV_T="-T"; else MV_T=""; fi
# stat di GNU e di BSD hanno formati diversi: byte e nome di un file, byte soltanto, modo in ottale.
if stat -c %s / >/dev/null 2>&1; then STAT_LIST=(-c '%s %n'); STAT_SIZE=(-c '%s'); STAT_MODE=(-c '%a')
else STAT_LIST=(-f '%z %N'); STAT_SIZE=(-f '%z'); STAT_MODE=(-f '%Lp'); fi
RUNID="${SLURM_JOB_ID:-${ARCHIVE_TEST_RUNID:-prova$$}}"
SELF="$0"

# ----------------------------------------------------------------------------------------------------- funzioni di base

tag_of() { printf '%s' "$1" | tr '/ ' '__'; }

spec_fields() {  # SF_REL SF_RULE SF_FILES SF_BYTES della voce $1 (nello stesso processo); 1 se non e' nell'elenco chiuso
  local s
  for s in "${ALL_SPECS[@]}"; do
    if [ "${s%%|*}" = "$1" ]; then IFS='|' read -r SF_NAME SF_REL SF_RULE SF_FILES SF_BYTES <<< "$s"; return 0; fi
  done
  return 1
}

listing() {  # "byte percorso" di ogni file regolare, percorsi relativi, in ordine. Solo metadati (stat): non apre i file.
  (cd "$1" && find . -type f -exec stat "${STAT_LIST[@]}" {} + | sort -k2)
}

# Regole di selezione, sull'elenco "byte percorso" della sorgente (standard input): tutti = ogni file; scelti = ogni file
# che non finisce in .pt, piu' i .pt di KEEP_PT; contorno = ogni file tranne gli array data_int16.npy e pose_200hz_f16.npy
# e, nella sola cartella data/processed/emg2pose_pose, tranne ./pose_stats.json (il file unico, che si copia a parte con
# lo sha256 fissato).
select_sizes() {  # $1 = voce
  spec_fields "$1" || return 1
  case "$SF_RULE" in
    tutti) cat ;;
    scelti)
      ARCHIVE_AWK_KEEP="$(printf '%s\n' "${KEEP_PT[@]}")" awk -v v="$1" '
        BEGIN { n = split(ENVIRON["ARCHIVE_AWK_KEEP"], a, "\n"); for (i = 1; i <= n; i++) keep[a[i]] = 1 }
        { p = $0; sub(/^[0-9]+ /, "", p); if (p !~ /[.]pt$/ || ((v "/" substr(p, 3)) in keep)) print }' ;;
    contorno)  # il file unico si toglie solo dalla cartella che lo contiene (u vuoto nelle altre)
      awk -v u="$(if [ "$SF_REL" = "${UNIQUE_REL%/*}" ]; then printf './%s' "${UNIQUE_REL##*/}"; fi)" '
        { p = $0; sub(/^[0-9]+ /, "", p); n = p; sub(/.*\//, "", n)
          if (n != "data_int16.npy" && n != "pose_200hz_f16.npy" && (u == "" || p != u)) print }' ;;
    *) return 1 ;;
  esac
}
sel_listing() { listing "$1" | select_sizes "$2"; }   # elenco dei file SCELTI della voce $2 nella cartella $1

hashes() {  # sha256 di ogni file, percorsi relativi, in ordine ("sha256, due spazi, percorso che comincia con ./")
  (cd "$1" && find . -type f -print0 | sort -z | xargs -0 -r $SHA_CMD)
}

hashes_of() {  # sha256 dei soli file dell'elenco $2 ("byte percorso"; percorso assoluto), nella cartella $1: stesso formato
  # e stesso ordine di hashes
  paths_of_sizes "$2" | tr '\n' '\0' | sort -z | (cd "$1" && xargs -0 -r $SHA_CMD)
}

folders() {  # albero delle cartelle, percorsi relativi, in ordine
  (cd "$1" && find . -type d | sort)
}

size_of() { stat "${STAT_SIZE[@]}" "$1"; }
sha_of() {  # sha256 di un file (64 cifre); 1 se non si calcola
  local h
  h=$($SHA_CMD < "$1" | cut -d' ' -f1) || return 1
  [ "${#h}" = 64 ] || return 1
  printf '%s\n' "$h"
}

phys() { (cd -P -- "$1" 2>/dev/null && pwd -P); }
under() {  # 0 se la cartella $1 sta fisicamente dentro la cartella $2 (o e' la stessa); 1 se sta altrove o non si legge
  local a b
  a=$(phys "$1"); b=$(phys "$2")
  [ -n "$a" ] && [ -n "$b" ] || return 1
  case "$a/" in "$b"/*) return 0 ;; esac
  return 1
}
# Percorsi fisici delle aree vere, letti una volta: se /leonardo_work o /leonardo_scratch fossero a loro volta link verso
# un altro prefisso (per esempio /lustre/...), un percorso risolto non comincerebbe con /leonardo.
REAL_PHYS=()
for _d in /leonardo_work /leonardo_scratch "$REAL_W_ROOT" "$REAL_S_ROOT"; do
  _p=$(phys "$_d"); if [ -n "$_p" ] && [ "$_p" != / ]; then REAL_PHYS[${#REAL_PHYS[@]}]="$_p"; fi
done
in_real_areas() {  # 0 se il percorso, com'e' scritto o risolto fisicamente (link), sta nelle aree vere di Leonardo
  local p r
  case "$1" in /leonardo*) return 0 ;; esac
  p=$(phys "$1"); [ -n "$p" ] || return 1
  case "$p" in /leonardo*) return 0 ;; esac
  for r in ${REAL_PHYS[@]+"${REAL_PHYS[@]}"}; do case "$p/" in "$r"/*) return 0 ;; esac; done
  return 1
}
selftest_base() {  # dove creare l'albero finto: TMPDIR, oppure /tmp se TMPDIR manca, non esiste o sta nelle aree vere
  local b="${TMPDIR:-/tmp}"
  if [ ! -d "$b" ] || in_real_areas "$b"; then b=/tmp; fi
  printf '%s\n' "$b"
}
count_lines() { wc -l < "$1" | tr -d ' '; }
sum_bytes() { awk '{s += $1} END {printf "%.0f", s + 0}' "$1"; }
write_new() { ( set -C; cat > "$1" ) 2>/dev/null; }   # scrive lo standard input in un file NUOVO: fallisce se esiste gia'
paths_of_sizes() { sed 's/^[0-9][0-9]* //' "$1"; }     # i percorsi di un elenco "byte percorso"

# Toglie da un manifest le righe dei percorsi elencati in $3 (uno per riga). $1 = sizes ("byte percorso") oppure sha256
# ("sha256, due spazi, percorso": il percorso comincia alla colonna 67). Il nome del file dei percorsi passa per
# l'ambiente e non per `awk -v`, che interpreterebbe le barre rovesciate.
minus_paths() {
  ARCHIVE_AWK_SKIP="$3" awk -v kind="$1" '
    BEGIN { sf = ENVIRON["ARCHIVE_AWK_SKIP"]; while ((getline line < sf) > 0) skip[line] = 1; close(sf) }
    { p = $0; if (kind == "sizes") sub(/^[0-9]+ /, "", p); else p = substr(p, 67); if (!(p in skip)) print }' "$2"
}

src_problem() {  # stampa il motivo per cui la sorgente non e' copiabile; niente se va bene
  local src="$1"
  if [ -L "$src" ]; then echo "la sorgente e' un link"; return 0; fi
  if [ ! -d "$src" ]; then echo "sorgente assente o non cartella"; return 0; fi
  if [ -n "$(find "$src" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then echo "link o file speciali dentro la sorgente"; return 0; fi
  if [ -n "$(find "$src" \( -name '*[[:cntrl:]]*' -o -name '*\\*' \) | head -n 1)" ]; then echo "nomi con caratteri di controllo o con la barra rovesciata dentro la sorgente"; return 0; fi
  return 0
}

expect_of() {  # "file byte" attesi per la voce ("0 0" = non fissati); nella prova li legge da attesi.txt, se c'e'
  local c="$1" line
  if [ "$TEST" = 1 ]; then
    if [ -f "$ARCHIVE_TEST_ROOT/attesi.txt" ]; then
      line=$(awk -v r="$c" '$1 == r { print $2, $3 }' "$ARCHIVE_TEST_ROOT/attesi.txt")
      if [ -n "$line" ]; then echo "$line"; return 0; fi
    fi
    echo "0 0"; return 0
  fi
  if spec_fields "$c"; then echo "$SF_FILES $SF_BYTES"; else echo "0 0"; fi
}

pin_of() {  # byte fissati per una copia d'archivio ($1 = percorso sotto WORK, $2 = byte dell'elenco); 0 = non fissati
  local line
  if [ "$TEST" = 1 ]; then  # nella prova i byte veri non valgono: li legge da attesi_gemelli.txt, se c'e'
    if [ -f "$ARCHIVE_TEST_ROOT/attesi_gemelli.txt" ]; then
      line=$(awk -v r="$1" '$1 == r { print $2 }' "$ARCHIVE_TEST_ROOT/attesi_gemelli.txt")
      if [ -n "$line" ]; then echo "$line"; return 0; fi
    fi
    echo 0; return 0
  fi
  echo "$2"
}

quota_line() { if [ "$TEST" = 1 ]; then echo "(prova: quota finta)"; else lfs quota -q -p "$PROJECT_ID" "$W" | tr '\n' ' '; echo; fi; }

# Legge l'uscita di `lfs quota -q -p` (percorso, kB usati, quota, limite, ...; il percorso lungo manda a capo la riga) e
# stampa quota - usati. Accetta solo numeri: quando un server non risponde lfs mette i valori inaffidabili fra parentesi
# quadre, e un "[123]" letto come 0 farebbe sembrare libera tutta la quota. Gli usati oltre la quota hanno un asterisco.
quota_free() {
  tr '\n' ' ' | awk '{ if ($2 !~ /^[0-9]+[*]?$/ || $3 !~ /^[0-9]+$/ || $3 + 0 <= 0) exit 1; printf "%.0f\n", $3 - $2 }'
}

free_kb() {  # kB liberi nella quota di progetto di $WORK (quota - usati); 1 se la quota non si legge con certezza
  local n v
  if [ "$TEST" = 1 ]; then
    if [ -n "${ARCHIVE_TEST_QUOTA_LINE:-}" ]; then printf '%s\n' "$ARCHIVE_TEST_QUOTA_LINE" | quota_free; return; fi
    if [ -n "${ARCHIVE_TEST_FREE_KB_SEQ:-}" ]; then  # la k-esima lettura da' il k-esimo valore (l'ultimo si ripete);
      # un valore che non e' un numero vale come una lettura fallita
      n=$(cat "$ARCHIVE_TEST_ROOT/.letture_quota" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$ARCHIVE_TEST_ROOT/.letture_quota"
      v=$(printf '%s\n' "$ARCHIVE_TEST_FREE_KB_SEQ" | tr ';' '\n' | awk -v n="$n" '{ last = $0; if (NR == n) { print; f = 1 } } END { if (!f) print last }')
      case "$v" in ''|*[!0-9]*) return 1 ;; esac
      echo "$v"; return 0
    fi
    echo "${ARCHIVE_TEST_FREE_KB:-999999999999}"; return 0
  fi
  lfs quota -q -p "$PROJECT_ID" "$W" | quota_free
}

queue_lines() {  # righe "id|nome|stato" dei job attivi dell'utente; 1 se la coda non risponde
  if [ "$TEST" = 1 ]; then
    if [ "${ARCHIVE_TEST_RUNNING_FAIL:-0}" = 1 ]; then return 1; fi
    printf '%s\n' "${ARCHIVE_TEST_RUNNING:-}" | tr ';' '\n'
    return 0
  fi
  squeue -a -h -u "${USER:-$(id -un)}" -o '%i|%j|%T'   # -a: anche le partizioni nascoste o non disponibili al gruppo
}

# Altri job dello storage (questo script, il ritorno del 10/12, la copia di conservazione della linea 3) in esecuzione o
# in avvio: due copie insieme si contenderebbero la quota. I job in coda e quelli che stanno solo chiudendo non fermano
# la copia. Lo stato e' l'ULTIMO campo della riga: un nome di job che contiene la barra verticale aggiunge campi in mezzo.
campaign_running() {  # stampa "nome (stato)"; 1 se la coda non risponde
  local out
  out=$(queue_lines) || return 1
  printf '%s\n' "$out" | awk -F'|' -v me="${SLURM_JOB_ID:-}" -v camp="$CAMPAIGN_JOBS" '
    NF >= 2 && $1 != me && $2 ~ camp {
      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"
      if (st != "PENDING" && st != "COMPLETING") print $2 " (" st ")"
    }'
}

in_a_list() {  # 0 se la voce $1 e' fra quelle da copiare (A_LIST)
  local x
  for x in ${A_LIST[@]+"${A_LIST[@]}"}; do if [ "$x" = "$1" ]; then return 0; fi; done
  return 1
}
a_index() {  # posizione della voce $1 in A_LIST; 1 se non c'e'
  local i=0 x
  for x in ${A_LIST[@]+"${A_LIST[@]}"}; do if [ "$x" = "$1" ]; then echo "$i"; return 0; fi; i=$((i + 1)); done
  return 1
}

dest_root_problem() {  # perche' l'archivio o le ricevute su $WORK non sono una destinazione sicura; niente se va bene
  local d pd pw ps
  pw=$(phys "$W"); ps=$(phys "$S")
  if [ -z "$pw" ]; then echo "WORK non si legge: $W"; return 0; fi
  for d in "$W/wearusfm_runs" "$(dirname "$OUT")"; do
    if [ -L "$d" ] || [ ! -d "$d" ]; then echo "non e' una cartella vera: $d"; return 0; fi
    pd=$(phys "$d")
    case "$pd/" in "$pw"/*) ;; *) echo "non sta fisicamente sotto WORK: $d e' ${pd:-illeggibile}"; return 0 ;; esac
    if [ -n "$ps" ]; then case "$pd/" in "$ps"/*) echo "sta fisicamente dentro SCRATCH: $d e' $pd"; return 0 ;; esac; fi
  done
  if [ -L "$ARCH" ]; then echo "la cartella dell'archivio e' un link: $ARCH -> $(readlink "$ARCH")"; return 0; fi
  if [ -e "$ARCH" ] && [ ! -d "$ARCH" ]; then echo "la cartella dell'archivio non e' una cartella: $ARCH"; return 0; fi
  if [ -L "$OUT" ]; then echo "la cartella delle ricevute e' un link: $OUT -> $(readlink "$OUT")"; return 0; fi
  return 0
}

level_problem() {  # un livello fra la cartella dell'archivio e la destinazione $1 che e' un link o non e' una cartella
  local p
  p=$(dirname "$1")
  while [ "${#p}" -gt "${#ARCH}" ]; do
    if [ -L "$p" ]; then echo "un livello dell'archivio e' un link: $p -> $(readlink "$p")"; return 0; fi
    if [ -e "$p" ] && [ ! -d "$p" ]; then echo "un livello dell'archivio non e' una cartella: $p"; return 0; fi
    p=$(dirname "$p")
  done
  return 0
}

archive_file_problem() {  # perche' una copia d'archivio su $WORK non puo' fare da gemello; niente se va bene
  local p="$W/$1" pin="$2" b
  if [ -L "$p" ]; then echo "e' un link"; return 0; fi
  if [ ! -f "$p" ]; then echo "assente o non e' un file"; return 0; fi
  if ! under "$(dirname "$p")" "$W"; then echo "la sua cartella non sta fisicamente sotto WORK"; return 0; fi
  if under "$(dirname "$p")" "$S"; then echo "la sua cartella sta fisicamente dentro SCRATCH"; return 0; fi
  b=$(size_of "$p") || { echo "dimensione non leggibile"; return 0; }
  if [ "$pin" != 0 ] && [ "$b" != "$pin" ]; then echo "ha $b byte, attesi $pin"; return 0; fi
  return 0
}

# Stato di una voce (ST): A = da copiare; D = archiviata e verificata (cartella vera nell'archivio con la ricevuta);
# X = situazione non prevista (ST_MSG dice quale): la voce viene rifiutata e nessuna copia parte.
state_of() {
  local c="$1" src dst stage tag rcpt p
  spec_fields "$c" || { ST=X; ST_MSG="voce fuori dall'elenco chiuso: $c"; return 0; }
  src="$S/$SF_REL"; dst="$ARCH/$SF_REL"
  stage="$dst$STAGE_SUFFIX"; tag=$(tag_of "$c"); rcpt="$OUT/$tag.archive.receipt.txt"; ST=X; ST_MSG=""
  if [ -n "$DEST_PROBLEM" ]; then ST_MSG="$DEST_PROBLEM"; return 0; fi
  p=$(level_problem "$dst"); if [ -n "$p" ]; then ST_MSG="$p"; return 0; fi
  if [ -L "$dst" ]; then ST_MSG="la destinazione e' un link: $dst -> $(readlink "$dst")"; return 0; fi
  if [ -e "$stage" ] || [ -L "$stage" ]; then
    ST_MSG="copia provvisoria presente (tentativo non concluso): $stage; serve una decisione: finche' resta li' la voce non si copia"; return 0
  fi
  if [ -e "$dst" ]; then
    if [ -d "$dst" ] && [ "$(head -n 1 "$rcpt" 2>/dev/null)" = "stato: ARCHIVIATA" ]; then ST=D
    else ST_MSG="destinazione presente senza la ricevuta di questo job: $dst; serve una decisione"; fi
    return 0
  fi
  if ls "$OUT/$tag."* >/dev/null 2>&1; then ST_MSG="ricevute o manifest in $OUT ($tag.*) senza la cartella nell'archivio: $dst; serve una decisione"; return 0; fi
  p=$(src_problem "$src")
  if [ -n "$p" ]; then ST_MSG="$p: $src"; return 0; fi
  ST=A
}

# Stato del file unico (U_ST): A = da copiare; D = copiato con la ricevuta; X = situazione non prevista (U_MSG).
unique_state() {
  local src="$S/$UNIQUE_REL" dst="$OUT/ingressi_congelati/$UNIQUE_NAME" rcpt="$OUT/$UNIQUE_TAG.receipt.txt" b
  U_ST=X; U_MSG=""
  if [ -n "$DEST_PROBLEM" ]; then U_MSG="$DEST_PROBLEM"; return 0; fi
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    if [ -f "$dst" ] && [ ! -L "$dst" ] && [ "$(head -n 1 "$rcpt" 2>/dev/null)" = "stato: COPIATO" ]; then U_ST=D
    else U_MSG="copia presente senza una ricevuta valida: $dst; serve una decisione"; fi
    return 0
  fi
  if [ -e "$rcpt" ] || [ -L "$rcpt" ]; then U_MSG="ricevuta senza la copia: $rcpt; serve una decisione"; return 0; fi
  if [ -L "$src" ]; then U_MSG="la sorgente e' un link: $src"; return 0; fi
  if [ ! -f "$src" ]; then U_MSG="sorgente assente o non e' un file: $src"; return 0; fi
  b=$(size_of "$src") || { U_MSG="dimensione non leggibile: $src"; return 0; }
  if [ "$UNIQUE_BYTES" != 0 ] && [ "$b" != "$UNIQUE_BYTES" ]; then U_MSG="la sorgente ha $b byte, attesi $UNIQUE_BYTES: $src"; return 0; fi
  U_ST=A
}

# Sola lettura: stato di ogni voce scelta. Riempie N_A N_D N_X ALL_KB ALL_BYTES U_TODO e, per le voci da copiare,
# A_LIST (nell'ordine dell'elenco), A_KB (kB scelti), A_BYTES (byte scelti), A_LOW (kB dei file non .pt, che si copiano
# comunque).
preflight() {
  local s c tag n b low l exp en eb note src
  N_A=0; N_D=0; N_X=0; ALL_KB=0; ALL_BYTES=0; A_LIST=(); A_KB=(); A_BYTES=(); A_LOW=(); U_TODO=0
  DEST_PROBLEM=$(dest_root_problem)
  for s in ${SPECS[@]+"${SPECS[@]}"}; do
    c="${s%%|*}"; tag=$(tag_of "$c"); n=0; b=0; low=0; en=0; eb=0
    spec_fields "$c"; src="$S/$SF_REL"
    state_of "$c"
    if [ "$ST" = A ]; then
      if l=$(sel_listing "$src" "$c" 2>/dev/null); then   # una sola lettura dei metadati per voce
        n=$(printf '%s' "$l" | awk 'END { print NR }')
        b=$(printf '%s\n' "$l" | awk '{s += $1} END {printf "%.0f", s + 0}')
        low=$(printf '%s\n' "$l" | awk '{ p = $0; sub(/^[0-9]+ /, "", p); if (p != "" && p !~ /[.]pt$/) s += $1 } END {printf "%.0f", s + 0}')
      else n=-1; fi
      exp=$(expect_of "$c"); en="${exp%% *}"; eb="${exp##* }"
      if [ "$n" -lt 0 ]; then ST=X; ST_MSG="l'elenco della sorgente non si legge: $src"
      elif [ "$n" -lt 1 ]; then ST=X; ST_MSG="sorgente senza file scelti: $src"
      elif [ "$en" != 0 ] && [ "$n" != "$en" ]; then ST=X; ST_MSG="la sorgente ha $n file scelti, attesi $en: $src"
      elif [ "$eb" != 0 ] && [ "$b" != "$eb" ]; then ST=X; ST_MSG="la sorgente ha $b byte scelti, attesi $eb: $src"
      fi
    fi
    case "$ST" in
      A) A_LIST[$N_A]="$c"; A_KB[$N_A]=$(( (b + 1023) / 1024 )); A_BYTES[$N_A]="$b"; A_LOW[$N_A]=$(( (low + 1023) / 1024 ))
         N_A=$((N_A+1)); ALL_KB=$((ALL_KB + (b + 1023) / 1024)); ALL_BYTES=$((ALL_BYTES + b))
         echo "voce $c ($SF_RULE, $SF_REL): DA COPIARE ($n file scelti, $b byte; attesi $en file, $eb byte; 0 = non fissati)" ;;
      D) N_D=$((N_D+1))
         if listing "$ARCH/$SF_REL" 2>/dev/null | cmp -s - "$OUT/$tag.copy.sizes"; then note="elenco dei file uguale al manifest della copia"
         else note="ATTENZIONE: l'elenco dei file non coincide piu' con il manifest della copia (scritture dopo l'archiviazione?)"; fi
         echo "voce $c: ARCHIVIATA (cartella vera nell'archivio, ricevuta presente; $note)" ;;
      *) N_X=$((N_X+1)); echo "voce $c: RIFIUTATA: $ST_MSG" ;;
    esac
  done
  if [ "$DO_UNIQUE" = 1 ]; then
    unique_state
    case "$U_ST" in
      A) U_TODO=1; echo "file unico $UNIQUE_REL: DA COPIARE ($UNIQUE_BYTES byte attesi; 0 = non fissati)" ;;
      D) echo "file unico $UNIQUE_REL: COPIATO (ricevuta presente)" ;;
      *) N_X=$((N_X+1)); echo "file unico $UNIQUE_REL: RIFIUTATO: $U_MSG" ;;
    esac
  fi
}

# Solo metadati: quali copie d'archivio possono fare da gemello e quali candidati hanno i loro stessi byte. Riempie
# USABLE ("percorso|byte"), CAND_BYTES (byte che NON si copierebbero se sha256 confermasse tutti i candidati) e, per
# voce, A_CAND (gli stessi byte, voce per voce).
twin_preview() {
  local t wrel pin msg b rel c p u hit i
  USABLE=(); CAND_BYTES=0; A_CAND=()
  for i in ${A_LIST[@]+"${!A_LIST[@]}"}; do A_CAND[$i]=0; done
  for t in "${TWIN_ARCHIVE[@]}"; do
    wrel="${t%%|*}"; pin=$(pin_of "$wrel" "${t##*|}")
    msg=$(archive_file_problem "$wrel" "$pin")
    if [ -n "$msg" ]; then echo "copia d'archivio su WORK NON utilizzabile come gemello ($msg): $wrel"; continue; fi
    b=$(size_of "$W/$wrel")
    USABLE[${#USABLE[@]}]="$wrel|$b"
    echo "copia d'archivio su WORK: $wrel ($b byte)"
  done
  for t in "${TWIN_CANDIDATES[@]}"; do
    rel="${t%%|*}"; c="${rel%%/*}"
    i=$(a_index "$c") || continue
    p="$S/$RUNS_REL/$rel"
    if [ -L "$p" ] || [ ! -f "$p" ]; then echo "candidato gemello assente nella sorgente: $rel"; continue; fi
    b=$(size_of "$p") || continue
    hit=""
    for u in ${USABLE[@]+"${USABLE[@]}"}; do if [ "${u##*|}" = "$b" ]; then hit="${u%%|*}"; fi; done
    if [ -n "$hit" ]; then
      CAND_BYTES=$((CAND_BYTES + b)); A_CAND[$i]=$(( ${A_CAND[$i]} + b ))
      echo "candidato gemello: $rel ($b byte; atteso uguale a ${t##*|}): sha256 da confrontare nel job"
    else
      echo "candidato senza una copia d'archivio con gli stessi byte: $rel ($b byte): si copia"
    fi
  done
}

# ----------------------------------------------------------------------------------------------------------- fotografia

snapshot_one() {  # elenco con i byte, albero e sha256 di ogni file scelto della voce; di nuovo i file e i byte attesi
  local c="$1" src tag n b exp en eb p
  spec_fields "$c" || { echo "voce fuori dall'elenco chiuso: $c"; return 1; }
  src="$S/$SF_REL"; tag=$(tag_of "$c")
  echo "=== FOTOGRAFIA $c"
  p=$(src_problem "$src")
  if [ -n "$p" ]; then echo "SORGENTE non copiabile ($p): $src"; return 1; fi
  sel_listing "$src" "$c" > "$ATT/$tag.source.sizes" || { echo "FALLITO l'elenco della sorgente"; return 1; }
  folders "$src" > "$ATT/$tag.source.dirs" || { echo "FALLITO l'albero della sorgente"; return 1; }
  n=$(count_lines "$ATT/$tag.source.sizes"); b=$(sum_bytes "$ATT/$tag.source.sizes")
  # Di nuovo il confronto con i file e i byte attesi: dai controlli iniziali possono essere passati minuti, e intanto la
  # pulizia puo' aver tolto file o un job puo' averne scritti.
  exp=$(expect_of "$c"); en="${exp%% *}"; eb="${exp##* }"
  if [ "$n" -lt 1 ] || { [ "$en" != 0 ] && [ "$n" != "$en" ]; } || { [ "$eb" != 0 ] && [ "$b" != "$eb" ]; }; then
    echo "LA SORGENTE ORA HA $n file scelti e $b byte, attesi $en file e $eb byte (0 = non fissati): nessuna copia"; return 1
  fi
  hashes_of "$src" "$ATT/$tag.source.sizes" > "$ATT/$tag.source.sha256" || { echo "FALLITO lo sha256 della sorgente"; return 1; }
  if [ "$(count_lines "$ATT/$tag.source.sha256")" != "$n" ]; then echo "SHA256 della sorgente INCOMPLETI"; return 1; fi
  # I due manifest devono elencare gli stessi percorsi: e' anche la prova che il percorso comincia alla colonna 67.
  if [ "$(cut -c67- "$ATT/$tag.source.sha256" | sort)" != "$(paths_of_sizes "$ATT/$tag.source.sizes" | sort)" ]; then
    echo "ELENCO e SHA256 della sorgente non elencano gli stessi file (la sorgente e' cambiata durante la fotografia?)"; return 1
  fi
  echo "fotografia: $n file scelti, $b byte, sha256 di ogni file"
}

# sha256 delle copie d'archivio utilizzabili, una lettura per file, una volta per job: "sha256 byte percorso sotto WORK".
twin_archive() {
  local t wrel pin msg h b
  : > "$ATT/gemelli.work" || return 1
  for t in "${TWIN_ARCHIVE[@]}"; do
    wrel="${t%%|*}"; pin=$(pin_of "$wrel" "${t##*|}")
    msg=$(archive_file_problem "$wrel" "$pin")
    if [ -n "$msg" ]; then echo "gemelli: copia d'archivio non utilizzabile ($msg): $wrel"; continue; fi
    b=$(size_of "$W/$wrel") || { echo "gemelli: dimensione non leggibile, copia d'archivio non utilizzabile: $wrel"; continue; }
    h=$(sha_of "$W/$wrel") || { echo "gemelli: sha256 non calcolato, copia d'archivio non utilizzabile: $wrel"; continue; }
    printf '%s %s %s\n' "$h" "$b" "$wrel" >> "$ATT/gemelli.work" || return 1
    echo "gemelli: copia d'archivio $wrel: $b byte, sha256 $h"
  done
  TWINS_READY=1
}

# Gemelli e doppi di una voce fotografata. Scrive $tag.skip (percorsi da non copiare), $tag.twins ("sha256, due spazi,
# percorso nella sorgente, due spazi, percorso sotto WORK, due spazi, byte"), $tag.doppi (lo stesso, con il percorso del
# file uguale della stessa voce al posto di quello sotto WORK) e i manifest attesi della copia. Riempie V_KB V_TW V_DU.
twin_voice() {
  local c="$1" tag ns ne nn nt nd
  tag=$(tag_of "$c")
  { : > "$ATT/$tag.skip" && : > "$ATT/$tag.twins" && : > "$ATT/$tag.doppi"; } || return 1
  if grep -q '[.]pt$' "$ATT/$tag.source.sizes"; then
    if [ "${TWINS_READY:-0}" != 1 ]; then twin_archive || return 1; fi
    # Tre file in ordine: copie d'archivio utilizzabili ("sha256 byte percorso"), byte dei file scelti, sha256 dei file
    # scelti. Un .pt e' un gemello se sha256 e byte coincidono con una copia d'archivio, un doppio se coincidono con un .pt
    # della stessa voce che viene prima in ordine di percorso (quello si copia).
    ARCHIVE_AWK_SKIP="$ATT/$tag.skip" ARCHIVE_AWK_TWINS="$ATT/$tag.twins" ARCHIVE_AWK_DUPS="$ATT/$tag.doppi" awk '
      FILENAME == ARGV[1] { w[$1 " " $2] = $3; next }
      FILENAME == ARGV[2] { q = $0; sub(/^[0-9]+ /, "", q); sz[q] = $1; next }
      { h = substr($0, 1, 64); p = substr($0, 67); if (p !~ /[.]pt$/) next
        k = h " " sz[p]
        if (k in w) { print p > ENVIRON["ARCHIVE_AWK_SKIP"]; print h "  " p "  " w[k] "  " sz[p] > ENVIRON["ARCHIVE_AWK_TWINS"]; next }
        if (k in first) { print p > ENVIRON["ARCHIVE_AWK_SKIP"]; print h "  " p "  " first[k] "  " sz[p] > ENVIRON["ARCHIVE_AWK_DUPS"]; next }
        first[k] = p }' "$ATT/gemelli.work" "$ATT/$tag.source.sizes" "$ATT/$tag.source.sha256" || return 1
  fi
  minus_paths sizes "$ATT/$tag.source.sizes" "$ATT/$tag.skip" > "$ATT/$tag.expected.sizes" || return 1
  minus_paths sha256 "$ATT/$tag.source.sha256" "$ATT/$tag.skip" > "$ATT/$tag.expected.sha256" || return 1
  ns=$(count_lines "$ATT/$tag.source.sizes"); ne=$(count_lines "$ATT/$tag.expected.sizes"); nn=$(count_lines "$ATT/$tag.skip")
  nt=$(count_lines "$ATT/$tag.twins"); nd=$(count_lines "$ATT/$tag.doppi")
  if [ $((ne + nn)) != "$ns" ] || [ "$(count_lines "$ATT/$tag.expected.sha256")" != "$ne" ] || [ $((nt + nd)) != "$nn" ]; then
    echo "gemelli e doppi: i conti della voce $c non tornano (scelti $ns file, da copiare $ne, gemelli $nt, doppi $nd)"; return 1
  fi
  awk -F'  ' '{ print "gemelli: " $2 " NON si copia: stessi byte (" $4 ") e stesso sha256 di " $3 }' "$ATT/$tag.twins"
  awk -F'  ' '{ print "doppi: " $2 " NON si copia: stessi byte (" $4 ") e stesso sha256 di " $3 ", che si copia" }' "$ATT/$tag.doppi"
  V_KB=$(( ($(sum_bytes "$ATT/$tag.expected.sizes") + 1023) / 1024 )); V_TW="$nt"; V_DU="$nd"
}

# --------------------------------------------------------------------------------------------------------------- copia

copy_unique() {
  local src="$S/$UNIQUE_REL" dir="$OUT/ingressi_congelati" dst h h2 b
  dst="$dir/$UNIQUE_NAME"
  echo "=== COPIA del file unico $UNIQUE_REL"
  if [ -L "$src" ] || [ ! -f "$src" ]; then echo "SORGENTE assente o non e' un file: $src"; return 1; fi
  b=$(size_of "$src") || { echo "FALLITA la lettura della dimensione di $src"; return 1; }
  if [ "$UNIQUE_BYTES" != 0 ] && [ "$b" != "$UNIQUE_BYTES" ]; then echo "LA SORGENTE ha $b byte, attesi $UNIQUE_BYTES: nessuna copia"; return 1; fi
  h=$(sha_of "$src") || { echo "FALLITO lo sha256 della sorgente: $src"; return 1; }
  if [ -n "$UNIQUE_SHA" ] && [ "$h" != "$UNIQUE_SHA" ]; then
    echo "LA SORGENTE ha sha256 $h, atteso $UNIQUE_SHA (quello congelato): nessuna copia"; return 1
  fi
  mkdir -p -- "$dir" || { echo "FALLITA la creazione di $dir"; return 1; }
  if [ -L "$dir" ] || ! under "$dir" "$W" || under "$dir" "$S"; then echo "RIFIUTATO: $dir non e' una cartella vera sotto WORK"; return 1; fi
  write_new "$dst" < "$src" || { echo "FALLITA la scrittura di $dst (esiste gia'?)"; return 1; }
  if [ "$TEST" = 1 ] && [ "${ARCHIVE_TEST_CORRUPT:-}" = uniquecorrupt ]; then  # solo nella cartella finta
    printf 'X' | dd of="$dst" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: copia del file unico alterata in $dst"
  fi
  h2=$(sha_of "$dst") || { echo "FALLITO lo sha256 della copia: $dst"; return 1; }
  if [ "$h2" != "$h" ]; then echo "LA COPIA ha sha256 $h2, la sorgente $h: copia lasciata in $dst per l'ispezione"; return 1; fi
  {
    echo "stato: COPIATO"
    echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $SELF_SHA"
    echo "sorgente: $src (non toccata)"
    echo "copia: $dst"
    echo "byte: $b; sha256 della sorgente e della copia: $h; sha256 atteso: ${UNIQUE_SHA:-non fissato}"
  } | write_new "$OUT/$UNIQUE_TAG.receipt.txt" || { echo "FALLITA la ricevuta del file unico (la copia e' in $dst)"; return 1; }
  echo "COPIATO: $UNIQUE_REL, $b byte, sha256 $h; copia in $dst; ricevuta $OUT/$UNIQUE_TAG.receipt.txt"
}

copy_one() {  # 0 archiviata; 5 la voce non sta sopra la soglia (nulla e' stato scritto per lei); 1 controllo fallito
  local c="$1" src dst stage tag n nb b kb ntw ndu free eff d line f m p sums victim wrel sh h2 seen par rule hook=""
  spec_fields "$c" || { echo "voce fuori dall'elenco chiuso: $c"; return 1; }
  src="$S/$SF_REL"; dst="$ARCH/$SF_REL"; rule="$SF_RULE"; stage="$dst$STAGE_SUFFIX"; tag=$(tag_of "$c")
  COPY_INDEX=$((COPY_INDEX + 1))
  if [ "$TEST" = 1 ] && [ "$COPY_INDEX" = "${ARCHIVE_TEST_CORRUPT_AT:-1}" ]; then hook="${ARCHIVE_TEST_CORRUPT:-}"; fi  # solo nella cartella finta
  echo "=== COPIA $c"
  n=$(count_lines "$ATT/$tag.source.sizes"); nb=$(count_lines "$ATT/$tag.expected.sizes"); b=$(sum_bytes "$ATT/$tag.expected.sizes")
  ntw=$(count_lines "$ATT/$tag.twins"); ndu=$(count_lines "$ATT/$tag.doppi"); kb=$(( (b + 1023) / 1024 ))
  echo "da copiare: $nb file su $n scelti, $b byte; non copiati perche' gia' su WORK con lo stesso sha256: $ntw; perche' uguali a un altro file della voce: $ndu"
  # La sorgente e' ancora quella della fotografia? Qui solo elenco e byte; il contenuto si riconfronta dopo la copia.
  { sel_listing "$src" "$c" > "$ATT/$tag.source.sizes.prima" && cmp -s "$ATT/$tag.source.sizes" "$ATT/$tag.source.sizes.prima"; } \
    || { echo "LA SORGENTE E' CAMBIATA dopo la fotografia (elenco o dimensioni): nessuna copia di questa voce"; return 1; }
  # Tetto e soglia di nuovo, con la quota riletta ORA: la quota e' del progetto e altri la usano mentre il job gira.
  # Vale il valore piu' prudente fra la lettura di adesso e quella iniziale meno i kB gia' copiati.
  free=$(free_kb) || { echo "FALLITA la lettura della quota prima di questa voce (valori assenti o inaffidabili): nessuna copia di questa voce"; return 1; }
  eff=$((FREE_START_KB - DONE_KB)); if [ "$free" -lt "$eff" ]; then eff="$free"; fi
  if [ $((DONE_KB + kb)) -gt "$MAX_COPY_KB" ]; then
    echo "TETTO: con i $kb kB di questa voce (gia' copiati $DONE_KB kB) si supera il tetto di $MAX_COPY_KB kB su cui e' stimato il limite di tempo: nessuna copia di questa voce"; return 1
  fi
  if [ $((eff - kb)) -lt "$MIN_FREE_KB" ]; then
    echo "SOGLIA: con i $kb kB di questa voce (gia' copiati $DONE_KB kB) si scende sotto la soglia della quota ($free kB liberi ora, $FREE_START_KB all'inizio, soglia $MIN_FREE_KB kB): la voce non si copia e il job si ferma qui"; return 5
  fi
  if [ -e "$dst" ] || [ -L "$dst" ]; then echo "RIFIUTATO: la destinazione esiste gia': $dst"; return 1; fi
  if [ -e "$stage" ] || [ -L "$stage" ]; then echo "RIFIUTATO: la copia provvisoria esiste gia': $stage"; return 1; fi
  par=$(dirname "$dst")
  mkdir -p -- "$par" || { echo "FALLITA la creazione di $par: nulla copiato per questa voce"; return 1; }
  p=$(level_problem "$dst")
  if [ -n "$p" ] || ! under "$par" "$ARCH"; then
    if [ -z "$p" ]; then p="sta fuori dall'archivio"; fi
    echo "RIFIUTATO: $par non e' una cartella vera dentro l'archivio ($p): nulla copiato per questa voce"; return 1
  fi
  if [ "$hook" = prestage ]; then mkdir -- "$stage"; echo "PROVA: un altro processo ha creato $stage un istante prima della copia"; fi
  mkdir -- "$stage" || { echo "FALLITA la creazione di $stage (creata da altri un istante prima?): nulla copiato per questa voce"; return 1; }
  while IFS= read -r d <&3; do
    if [ "$d" = . ]; then continue; fi
    mkdir -p -- "$stage/$d" || { echo "FALLITA la creazione della cartella $d: copia parziale lasciata in $stage per l'ispezione"; return 1; }
  done 3< "$ATT/$tag.source.dirs"
  while IFS= read -r line <&3; do
    f="${line#* }"
    cp -p -- "$src/$f" "$stage/$f" \
      || { echo "FALLITA la copia di $f: copia parziale lasciata in $stage per l'ispezione; sorgente intatta"; return 1; }
  done 3< "$ATT/$tag.expected.sizes"
  while IFS= read -r d <&3; do  # modi delle cartelle come nella sorgente (le date delle cartelle non si conservano)
    { m=$(stat "${STAT_MODE[@]}" "$src/$d") && chmod "$m" "$stage/$d"; } \
      || { echo "FALLITO il modo della cartella $d: copia lasciata in $stage per l'ispezione"; return 1; }
  done 3< "$ATT/$tag.source.dirs"

  if [ -n "$hook" ]; then  # solo nella cartella finta
    victim="$(find "$stage" -type f | sort | head -n 1)"
    case "$hook" in
      size) printf 'x' >> "$victim"; echo "PROVA: copia alterata (size) in $victim" ;;
      content) printf 'X' | dd of="$victim" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: copia alterata (content) in $victim" ;;
      missing) rm -f -- "$victim"; echo "PROVA: file tolto dalla copia: $victim" ;;
      srcchange) printf 'scritto durante la copia\n' > "$src/nuovo_durante.json"; echo "PROVA: un job ha scritto nella sorgente durante la copia" ;;
      srcrewrite) printf 'X' | dd of="$src/a.json" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: un job ha riscritto un file della sorgente dopo che cp l'aveva letto, stessa dimensione" ;;
      stagelink) ln -s /dev/null "$stage/link_comparso"; echo "PROVA: nella copia c'e' un link" ;;
      srcdir) mkdir -- "$src/cartella_comparsa"; echo "PROVA: una cartella vuota e' comparsa nella sorgente dopo la fotografia" ;;
      srclink) ln -s /dev/null "$src/link_comparso"; echo "PROVA: un link e' comparso nella sorgente dopo la fotografia" ;;
      twinrewrite)
        while IFS= read -r line <&3; do
          wrel=$(printf '%s\n' "$line" | awk -F'  ' '{ print $3 }')
          printf 'X' | dd of="$W/$wrel" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: la copia d'archivio $wrel e' stata riscritta dopo il confronto"
        done 3< "$ATT/$tag.twins" ;;
      twinmove)
        while IFS= read -r line <&3; do
          wrel=$(printf '%s\n' "$line" | awk -F'  ' '{ print $3 }')
          moved="$S/gemello_spostato_${wrel//\//_}"
          if [ -f "$W/$wrel" ] && [ ! -L "$W/$wrel" ]; then
            mv -- "$W/$wrel" "$moved" && ln -s "$moved" "$W/$wrel"
            echo "PROVA: la copia d'archivio $wrel e' diventata un link verso scratch dopo il confronto, stesso contenuto"
          fi
        done 3< "$ATT/$tag.twins" ;;
      prestage|predst|sigterm|kill|afterrename|afterphoto|afterphotosize|srcshrink|srcgrow|uniquecorrupt) : ;;  # agiscono altrove
      *) echo "ARCHIVE_TEST_CORRUPT non valido"; return 1 ;;
    esac
  fi

  # La copia deve contenere solo file regolari e cartelle, gli stessi file con gli stessi byte, lo stesso albero e lo
  # stesso sha256 per ogni file copiato.
  if [ -n "$(find "$stage" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then
    echo "LA COPIA contiene link o file speciali: copia lasciata in $stage per l'ispezione"; return 1
  fi
  listing "$stage" > "$ATT/$tag.copy.sizes" || { echo "FALLITO l'elenco della copia"; return 1; }
  cmp -s "$ATT/$tag.expected.sizes" "$ATT/$tag.copy.sizes" \
    || { echo "DIFFERENZE di elenco o di dimensioni: copia lasciata in $stage per l'ispezione"; return 1; }
  folders "$stage" > "$ATT/$tag.copy.dirs" || { echo "FALLITO l'albero della copia"; return 1; }
  cmp -s "$ATT/$tag.source.dirs" "$ATT/$tag.copy.dirs" \
    || { echo "DIFFERENZE nell'albero delle cartelle: copia lasciata in $stage per l'ispezione"; return 1; }
  hashes "$stage" > "$ATT/$tag.copy.sha256" || { echo "FALLITO lo sha256 della copia"; return 1; }
  cmp -s "$ATT/$tag.expected.sha256" "$ATT/$tag.copy.sha256" \
    || { echo "DIFFERENZE di contenuto (sha256): copia lasciata in $stage per l'ispezione"; return 1; }
  # La sorgente si rilegge per intero: un file riscritto con la stessa dimensione dopo che cp lo ha letto sfugge all'elenco.
  sel_listing "$src" "$c" > "$ATT/$tag.source.sizes.dopo" || { echo "FALLITO il secondo elenco della sorgente"; return 1; }
  cmp -s "$ATT/$tag.source.sizes" "$ATT/$tag.source.sizes.dopo" \
    || { echo "LA SORGENTE E' CAMBIATA durante la copia: copia lasciata in $stage per l'ispezione"; return 1; }
  folders "$src" > "$ATT/$tag.source.dirs.dopo" || { echo "FALLITO il secondo albero della sorgente"; return 1; }
  cmp -s "$ATT/$tag.source.dirs" "$ATT/$tag.source.dirs.dopo" \
    || { echo "LA SORGENTE E' CAMBIATA durante la copia (albero delle cartelle): copia lasciata in $stage per l'ispezione"; return 1; }
  p=$(src_problem "$src")
  if [ -n "$p" ]; then echo "LA SORGENTE E' CAMBIATA durante la copia ($p): copia lasciata in $stage per l'ispezione"; return 1; fi
  hashes_of "$src" "$ATT/$tag.source.sizes" > "$ATT/$tag.source.sha256.dopo" || { echo "FALLITO il secondo sha256 della sorgente"; return 1; }
  cmp -s "$ATT/$tag.source.sha256" "$ATT/$tag.source.sha256.dopo" \
    || { echo "LA SORGENTE E' CAMBIATA durante la copia (contenuto di un file): copia lasciata in $stage per l'ispezione"; return 1; }
  # I file non copiati valgono solo finche' la copia d'archivio su WORK e' quella confrontata: si rilegge anche lei
  # (una volta sola se fa da gemello a due file della stessa voce: i due hanno per forza lo stesso sha256). I doppi non
  # serve rileggerli: la sorgente riletta sopra ha ancora gli sha256 della fotografia.
  seen=" "
  while IFS= read -r line <&3; do
    sh=$(printf '%s\n' "$line" | awk -F'  ' '{ print $1 }'); wrel=$(printf '%s\n' "$line" | awk -F'  ' '{ print $3 }')
    case "$seen" in *" $wrel "*) continue ;; esac
    seen="$seen$wrel "
    p=$(archive_file_problem "$wrel" "$(printf '%s\n' "$line" | awk -F'  ' '{ print $4 }')")
    if [ -n "$p" ]; then echo "LA COPIA D'ARCHIVIO usata come gemello non vale piu' ($p): $wrel; copia lasciata in $stage per l'ispezione"; return 1; fi
    h2=$(sha_of "$W/$wrel") || { echo "FALLITO il secondo sha256 della copia d'archivio $wrel: copia lasciata in $stage"; return 1; }
    if [ "$h2" != "$sh" ]; then echo "LA COPIA D'ARCHIVIO usata come gemello e' cambiata dopo il confronto: $wrel; copia lasciata in $stage per l'ispezione"; return 1; fi
  done 3< "$ATT/$tag.twins"

  # Solo ora i manifest prendono il nome definitivo: esistono in $OUT soltanto per copie verificate, e mai sovrascritti.
  for f in source.sizes source.dirs source.sha256 copy.sizes copy.dirs copy.sha256 twins doppi; do
    { write_new "$OUT/$tag.$f" < "$ATT/$tag.$f" && cmp -s "$ATT/$tag.$f" "$OUT/$tag.$f"; } \
      || { echo "FALLITA la scrittura del manifest $OUT/$tag.$f (esiste gia' o non si scrive): copia lasciata in $stage"; return 1; }
  done
  sums=$(cd "$OUT" && $SHA_CMD -- "$tag.source.sizes" "$tag.source.dirs" "$tag.source.sha256" "$tag.copy.sizes" "$tag.copy.dirs" "$tag.copy.sha256" "$tag.twins" "$tag.doppi") \
    || { echo "FALLITO lo sha256 dei manifest: copia lasciata in $stage"; return 1; }
  # Fra la rinomina e la ricevuta un segnale (limite di tempo, scancel) non deve fermare il job: una cartella con il nome
  # definitivo deve avere la sua ricevuta.
  trap '' TERM INT HUP
  if [ "$hook" = predst ]; then mkdir -- "$dst"; echo "PROVA: un altro processo ha creato $dst un istante prima della rinomina"; fi
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    trap - TERM INT HUP; echo "RIFIUTATO: la destinazione e' comparsa durante la copia: $dst; copia verificata lasciata in $stage"; return 1
  fi
  mv $MV_T -- "$stage" "$dst" || { trap - TERM INT HUP; echo "FALLITA la rinomina: copia verificata lasciata in $stage"; return 1; }
  case "$hook" in  # solo nella cartella finta
    sigterm) kill -TERM $$ ;;
    kill) kill -KILL $$ ;;
    afterrename) printf 'x' >> "$dst/a.json"; echo "PROVA: un file della cartella e' cambiato subito dopo la rinomina" ;;
  esac
  if [ -L "$dst" ] || [ ! -d "$dst" ] || [ -e "$stage" ] || [ -L "$stage" ] || [ -e "$dst/${stage##*/}" ]; then
    trap - TERM INT HUP; echo "STATO FINALE INATTESO per $c: la rinomina e' stata eseguita ma $dst non e' la cartella attesa; nessuna ricevuta"; return 1
  fi
  { listing "$dst" > "$ATT/$tag.final.sizes" && cmp -s "$ATT/$tag.expected.sizes" "$ATT/$tag.final.sizes"; } \
    || { trap - TERM INT HUP; echo "ELENCO FINALE diverso dal manifest: $dst; la rinomina e' stata eseguita e NON c'e' la ricevuta"; return 1; }
  {
    echo "stato: ARCHIVIATA"
    echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $SELF_SHA"
    echo "voce: $c; regola di selezione: $rule"
    echo "sorgente: $src (non toccata; i file scelti sono stati letti)"
    echo "copia: $dst"
    echo "file scelti della sorgente: $n; copiati: $nb, $b byte; non copiati perche' identici (byte e sha256) a file gia' su WORK: $ntw; perche' identici a un altro file copiato della stessa voce: $ndu"
    echo "elenchi dei non copiati: $tag.twins (sha256, percorso nella sorgente, percorso sotto $W, byte) e $tag.doppi (sha256, percorso nella sorgente, percorso del file uguale nella stessa voce, byte); campi separati da due spazi"
    echo "verifiche: sha256 di ogni file copiato uguale a quello della sorgente; nella copia solo file regolari e cartelle; stesso albero; file scelti della sorgente riletti per intero dopo la copia e trovati uguali alla fotografia; copie d'archivio usate come gemelli rilette dopo la copia e trovate uguali; modi e date dei file copiati con cp -p (non riverificati file per file); modi delle cartelle come nella sorgente, date delle cartelle non conservate"
    echo "file di lavoro del tentativo: $ATT"
    printf '%s\n' "$sums"
  } | write_new "$OUT/$tag.archive.receipt.txt" \
    || { trap - TERM INT HUP; echo "FALLITA la ricevuta: la cartella e' in $dst ma senza ricevuta (un nuovo tentativo la rifiuterebbe: serve una decisione)"; return 1; }
  trap - TERM INT HUP
  DONE_KB=$((DONE_KB + kb))
  echo "ARCHIVIATA: $c, $nb file copiati ($b byte), $ntw gia' su WORK, $ndu doppi; cartella $dst; ricevuta $OUT/$tag.archive.receipt.txt"
}

main_copy() {
  local c free names ok=0 bad=0 stop=0 best first fsrc low i=0 rc
  preflight
  if [ "$N_X" -gt 0 ]; then echo "=== $N_X voci rifiutate: nessuna copia eseguita ==="; return 1; fi
  if [ "$N_A" -eq 0 ] && [ "$U_TODO" = 0 ]; then echo "=== niente da copiare (archiviate=$N_D) ==="; return 0; fi
  names=$(campaign_running) || { echo "=== la coda non risponde: copia rifiutata, nulla e' cambiato ==="; return 3; }
  if [ -n "$names" ]; then
    echo "=== un altro job dello storage e' in esecuzione: copia rifiutata, nulla e' cambiato ==="
    printf '%s\n' "$names" | sed 's/^/   attivo: /'
    return 3
  fi
  twin_preview
  if [ "$ALL_KB" -gt "$MAX_COPY_KB" ]; then
    echo "=== i file scelti delle voci da copiare pesano $ALL_KB kB, piu' del tetto di $MAX_COPY_KB kB su cui e' stimato il limite di tempo: nessuna copia eseguita ==="; return 1
  fi
  free=$(free_kb) || { echo "FALLITA la lettura della quota (valori assenti o inaffidabili): nessuna copia eseguita"; return 1; }
  best=$(( (ALL_BYTES - CAND_BYTES + 1023) / 1024 ))
  echo "quota di progetto di WORK: $free kB liberi; voci da copiare: $N_A, $ALL_KB kB scelti, $best kB se sha256 conferma tutti i candidati gemelli (i doppi possono togliere altro); soglia: $MIN_FREE_KB kB liberi dopo ogni voce, voci nell'ordine dell'elenco"
  if [ "$free" -lt "$MIN_FREE_KB" ]; then
    echo "=== quota gia' sotto la soglia ($free kB liberi, soglia $MIN_FREE_KB kB): nessun file letto, nessuna copia eseguita (codice 5) ==="; return 5
  fi
  { mkdir -p -- "$OUT/tentativi" && mkdir -- "$ATT"; } || { echo "FALLITA la creazione di $ATT (esiste gia'?)"; return 1; }
  if [ -L "$OUT" ] || ! under "$OUT" "$W" || under "$OUT" "$S"; then echo "RIFIUTATO: $OUT non e' una cartella vera sotto WORK: nessuna copia eseguita"; return 1; fi
  # Il file unico per primo: pesa pochi kB, non si rigenera, e non deve aspettare la fotografia di decine di GiB.
  if [ "$U_TODO" = 1 ]; then
    copy_unique || { echo "=== file unico non copiato: mi fermo, nessuna cartella copiata ==="; return 1; }
  fi
  if [ "$N_A" -gt 0 ]; then
    mkdir -p -- "$ARCH" || { echo "FALLITA la creazione di $ARCH: nessuna cartella copiata"; return 1; }
    if [ -L "$ARCH" ] || ! under "$ARCH" "$W" || under "$ARCH" "$S"; then echo "RIFIUTATO: $ARCH non e' una cartella vera sotto WORK: nessuna cartella copiata"; return 1; fi
  fi
  first="${A_LIST[0]:-}"; fsrc=""
  if [ -n "$first" ]; then spec_fields "$first"; fsrc="$S/$SF_REL"; fi
  if [ "$TEST" = 1 ] && [ -n "$first" ]; then  # solo nella cartella finta
    case "${ARCHIVE_TEST_CORRUPT:-}" in
      srcshrink) rm -f -- "$fsrc/a.json"; echo "PROVA: un file della prima sorgente e' sparito dopo i controlli iniziali" ;;
      srcgrow) head -c 2048 /dev/zero >> "$fsrc/a.json"; echo "PROVA: un file della prima sorgente e' cresciuto dopo i controlli iniziali" ;;
    esac
  fi
  FREE_START_KB="$free"; DONE_KB=0; COPY_INDEX=0; N_TWINS=0; N_DUPS=0; TWINS_READY=0
  for c in ${A_LIST[@]+"${A_LIST[@]}"}; do
    low="${A_LOW[$i]}"; i=$((i + 1))
    # Prima di leggere la voce: i suoi file non .pt si copiano comunque; se nemmeno loro stanno sopra la soglia, il job
    # si ferma senza aprire i file della voce.
    if [ $((FREE_START_KB - DONE_KB - low)) -lt "$MIN_FREE_KB" ]; then
      echo "SOGLIA: i soli file non .pt della voce $c ($low kB) non stanno sopra la soglia ($((FREE_START_KB - DONE_KB)) kB liberi stimati, soglia $MIN_FREE_KB kB): nessun file della voce letto"
      stop=1; break
    fi
    snapshot_one "$c" || { bad=1; echo "=== fotografia fallita: mi fermo, le voci successive non vengono copiate ==="; break; }
    twin_voice "$c" || { bad=1; echo "=== confronto di gemelli e doppi fallito: mi fermo, le voci successive non vengono copiate ==="; break; }
    echo "piano della voce $c: da copiare $V_KB kB; gemelli confermati $V_TW, doppi $V_DU"
    if [ "$TEST" = 1 ] && [ "$c" = "$first" ]; then  # solo nella cartella finta: la sorgente cambia fra la fotografia e la copia
      case "${ARCHIVE_TEST_CORRUPT:-}" in
        afterphoto) printf 'X' | dd of="$fsrc/a.json" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: un file della prima sorgente e' stato riscritto dopo la fotografia, stessa dimensione" ;;
        afterphotosize) printf 'x' >> "$fsrc/a.json"; echo "PROVA: un file della prima sorgente e' cresciuto dopo la fotografia" ;;
      esac
    fi
    copy_one "$c"; rc=$?
    case "$rc" in
      0) ok=$((ok + 1)); N_TWINS=$((N_TWINS + V_TW)); N_DUPS=$((N_DUPS + V_DU)) ;;
      5) stop=1; break ;;
      *) bad=1; echo "=== mi fermo alla prima voce fallita: le voci successive non vengono copiate ==="; break ;;
    esac
  done
  echo "=== riepilogo (copy): archiviate e verificate=$ok su $N_A da copiare; fallite=$bad; fermate dalla soglia=$stop; gemelli confermati: $N_TWINS file; doppi: $N_DUPS file; in tutto: $DONE_KB kB copiati; $(date '+%H:%M:%S') ==="
  if [ "$bad" != 0 ]; then return 1; fi
  if [ "$stop" != 0 ]; then echo "=== fermato dalla soglia dello spazio (codice 5): le voci da quella in poi restano da copiare ==="; return 5; fi
  [ "$ok" -eq "$N_A" ]
}

main_dryrun() {
  local free names best i c cum_all=0 cum_best=0 vb
  preflight
  twin_preview
  best=$(( (ALL_BYTES - CAND_BYTES + 1023) / 1024 ))
  if free=$(free_kb); then
    echo "quota di progetto di WORK: $free kB liberi; da copiare fra $best kB (se sha256 conferma tutti i candidati gemelli) e $ALL_KB kB (se non ne conferma nessuno; i doppi possono togliere altro); dopo resterebbero fra $((free - ALL_KB)) e $((free - best)) kB (soglia $MIN_FREE_KB kB dopo ogni voce)"
    echo "spazio che resterebbe dopo ogni voce, nell'ordine di copia (senza gemelli e doppi | con tutti i candidati gemelli):"
    i=0
    for c in ${A_LIST[@]+"${A_LIST[@]}"}; do
      vb=$(( (${A_BYTES[$i]} - ${A_CAND[$i]:-0} + 1023) / 1024 ))
      cum_all=$((cum_all + ${A_KB[$i]})); cum_best=$((cum_best + vb))
      echo "   $c: ${A_KB[$i]} kB scelti ($vb con i gemelli); dopo: $((free - cum_all)) | $((free - cum_best)) kB$( [ $((free - cum_best)) -lt "$MIN_FREE_KB" ] && echo ' (SOTTO LA SOGLIA anche con i gemelli)')"
      i=$((i + 1))
    done
    if [ "$free" -lt "$MIN_FREE_KB" ]; then echo "ATTENZIONE: quota gia' sotto la soglia: copy si fermerebbe subito (codice 5)"
    elif [ "$N_A" -gt 0 ] && [ "$((free - best))" -lt "$MIN_FREE_KB" ]; then echo "ATTENZIONE: anche con tutti i candidati gemelli non entrano tutte le voci: copy si fermerebbe davanti alla prima che non sta sopra la soglia (codice 5), salvo doppi"
    elif [ "$N_A" -gt 0 ] && [ "$((free - ALL_KB))" -lt "$MIN_FREE_KB" ]; then echo "ATTENZIONE: tutte le voci entrano solo se sha256 conferma abbastanza gemelli o doppi: lo dice il job, voce per voce"; fi
  else
    echo "quota di progetto di WORK: non letta con certezza (valori assenti o inaffidabili: copy si fermerebbe)"
  fi
  if [ "$N_A" -gt 0 ] && [ "$ALL_KB" -gt "$MAX_COPY_KB" ]; then
    echo "ATTENZIONE: i file scelti pesano $ALL_KB kB, piu' del tetto di $MAX_COPY_KB kB su cui e' stimato il limite di tempo: copy si fermerebbe"
  fi
  if names=$(campaign_running); then
    if [ -n "$names" ]; then
      echo "job dello storage in esecuzione ora (copy si fermerebbe con il codice 3):"
      printf '%s\n' "$names" | sed 's/^/   /'
    else echo "nessun altro job dello storage in esecuzione ora"; fi
  else
    echo "coda non letta (copy si fermerebbe con il codice 3)"
  fi
  echo "=== riepilogo (dry-run): da copiare=$N_A archiviate=$N_D rifiutate=$N_X; file unico da copiare=$U_TODO; nessuna scrittura ==="
  [ "$N_X" -eq 0 ]
}

# ------------------------------------------------------------------------------------------------------------- autotest

st_ok() { ST_PASS=$((ST_PASS+1)); echo "  ok       $1"; }
st_ko() {
  ST_FAIL=$((ST_FAIL+1)); echo "  FALLITO  $1"
  if [ -n "${ST_LOG:-}" ] && [ -f "$ST_LOG" ]; then sed -n '1,80p' "$ST_LOG" | sed 's/^/      | /'; fi
}
st_rc() { if [ "$ST_RC" = "$1" ]; then st_ok "$2 (codice $ST_RC)"; else st_ko "$2: codice $ST_RC, atteso $1"; fi; }
st_check() { local d="$1"; shift; if "$@"; then st_ok "$d"; else st_ko "$d"; fi; }
is_link() { [ -L "$1" ]; }
not_real() { ! in_real_areas "$1"; }
real_alias() {  # un'area vera il cui percorso fisico NON comincia con /leonardo: un link che ci porta deve essere riconosciuto
  local d="$1/area_con_altro_prefisso" l="$1/link_verso_l_area" rc
  mkdir -p "$d/sotto" && ln -s "$d/sotto" "$l" || return 1
  ( REAL_PHYS=("$(phys "$d")"); in_real_areas "$l" ); rc=$?
  rm -f -- "$l"
  [ "$rc" = 0 ] && ! in_real_areas "$d/sotto"
}
is_realdir() { [ -d "$1" ] && [ ! -L "$1" ]; }
absent() { [ ! -e "$1" ] && [ ! -L "$1" ]; }
same() { cmp -s "$1" "$2"; }
same_mode() { [ "$(ls -ld "$1" | cut -c1-10)" = "$(ls -ld "$2" | cut -c1-10)" ]; }
logged() { grep -q -- "$1" "$ST_LOG"; }
not_logged() { ! grep -q -- "$1" "$ST_LOG"; }
lines_are() { [ "$(count_lines "$1")" = "$2" ]; }
empty_dir() { [ -d "$1" ] && [ -z "$(ls -A "$1")" ]; }
st_blob() { awk -v t="$1" 'BEGIN { for (i = 0; i < 120; i++) printf "%s riga %04d di riempimento\n", t, i }'; }
st_src() { spec_fields "$2" && printf '%s\n' "$1/scratch/$SF_REL"; }          # sorgente finta della voce $2
st_dst() { spec_fields "$2" && printf '%s\n' "$1/work/$ARCH_REL/$SF_REL"; }    # copia nell'archivio finto della voce $2
write_new_refuses() { printf 'primo\n' > "$1" && ! { printf 'secondo\n' | write_new "$1"; } && [ "$(cat "$1")" = primo ]; }
ST_OUT_REL="work/$OUT_REL"

# Albero finto con TUTTE le voci dell'elenco chiuso: sorgenti sotto scratch/ (con file scelti e file esclusi da ogni
# regola), un run che su work/ c'era gia' e le copie d'archivio sotto work/. Nove candidati gemelli su undici sono uguali
# alla loro copia d'archivio; due hanno gli stessi byte e un altro contenuto (ST_DIFF_1, ST_DIFF_2) e devono essere
# copiati. Due .pt scelti della stessa voce sono uguali fra loro (ST_DUP_A si copia, ST_DUP_B no).
ST_DIFF_1="consolidation_20261104/T100-G/checkpoint_step0030000.pt"
ST_DIFF_2="scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint.pt"
ST_DUP_A="scaling_300m_20261104/T100-G-300M-5000/checkpoint.pt"
ST_DUP_B="scaling_300m_20261104/T100-G-300M-5000/checkpoint_step0005000.pt"
st_tree() {
  local root="$1" s c rel rule i=0 t wrel a k n=0
  mkdir -p "$root/work/$RUNS_REL/sanity_0310" "$root/work/wearusfm_runs/results" "$root/scratch/$(dirname "$UNIQUE_REL")" || return 1
  : > "$root/.cartella_di_prova" || return 1
  printf 'un run che su work c era gia\n' > "$root/work/$RUNS_REL/sanity_0310/config.json" || return 1
  for s in "${ALL_SPECS[@]}"; do
    c="${s%%|*}"; i=$((i+1)); spec_fields "$c"; rel="$SF_REL"; rule="$SF_RULE"
    mkdir -p "$root/scratch/$rel/sub/vuota" || return 1
    printf 'voce %s file a\n' "$i" > "$root/scratch/$rel/a.json" || return 1
    printf 'voce %s file b con uno spazio nel nome\n' "$i" > "$root/scratch/$rel/sub/b c.bin" || return 1
    cp -p /etc/hosts "$root/scratch/$rel/vecchio.txt" || return 1   # un file con una data di modifica vecchia
    chmod 750 "$root/scratch/$rel/sub" || return 1                  # un modo diverso dal predefinito
    case "$rule" in
      scelti)
        printf 'voce %s checkpoint escluso\n' "$i" > "$root/scratch/$rel/sub/escluso.pt" || return 1
        for k in "${KEEP_PT[@]}"; do
          case "$k" in "$c"/*) mkdir -p "$root/scratch/$RUNS_REL/$(dirname "$k")" && st_blob "scelto $k" > "$root/scratch/$RUNS_REL/$k" || return 1 ;; esac
        done ;;
      contorno)
        mkdir -p "$root/scratch/$rel/sogg/sess" || return 1
        printf '{"voce": %s}\n' "$i" > "$root/scratch/$rel/sogg/sess/metadata.json" || return 1
        printf 'array escluso %s\n' "$i" > "$root/scratch/$rel/sogg/sess/data_int16.npy" || return 1
        printf 'pose escluse %s\n' "$i" > "$root/scratch/$rel/sogg/sess/pose_200hz_f16.npy" || return 1
        printf 'maschera %s\n' "$i" > "$root/scratch/$rel/sogg/sess/pose_valid.npy" || return 1 ;;
      tutti)
        printf 'voce %s stati\n' "$i" > "$root/scratch/$rel/sub/stati.pt" || return 1 ;;
    esac
  done
  for t in "${TWIN_ARCHIVE[@]}"; do
    wrel="${t%%|*}"; n=$((n+1))
    mkdir -p "$root/work/$(dirname "$wrel")" || return 1
    st_blob "archivio $n" > "$root/work/$wrel" || return 1
  done
  for t in "${TWIN_CANDIDATES[@]}"; do
    k="${t%%|*}"; a=""
    for s in "${TWIN_ARCHIVE[@]}"; do wrel="${s%%|*}"; if [ "${wrel##*/}" = "${t##*|}" ]; then a="$wrel"; fi; done
    [ -n "$a" ] || return 1
    mkdir -p "$root/scratch/$RUNS_REL/$(dirname "$k")" || return 1
    if [ "$k" = "$ST_DIFF_1" ] || [ "$k" = "$ST_DIFF_2" ]; then
      tr 'a' 'A' < "$root/work/$a" > "$root/scratch/$RUNS_REL/$k" || return 1   # stessi byte, altro contenuto
    else
      cp "$root/work/$a" "$root/scratch/$RUNS_REL/$k" || return 1
    fi
  done
  cp "$root/scratch/$RUNS_REL/$ST_DUP_B" "$root/scratch/$RUNS_REL/$ST_DUP_A" || return 1   # due .pt uguali nella stessa voce
  printf '{"statistiche": "finte", "nota": "file unico della prova"}\n' > "$root/scratch/$UNIQUE_REL" || return 1
  : > "$root/.albero_pronto" || return 1   # creato per ultimo: nessun file dell'albero deve risultare piu' nuovo di lui
}

st_run() {  # $1 = radice, $2 = modo, poi assegnazioni VAR=valore per env; log in ST_LOG, codice in ST_RC
  local root="$1" mode="$2"; shift 2
  ST_N=$((ST_N+1)); ST_LOG="$root/log.$ST_N.$mode"
  env -u ARCHIVE_ITEMS -u ARCHIVE_TEST_CORRUPT -u ARCHIVE_TEST_CORRUPT_AT -u ARCHIVE_TEST_RUNNING -u ARCHIVE_TEST_RUNNING_FAIL \
      -u ARCHIVE_TEST_FREE_KB -u ARCHIVE_TEST_FREE_KB_SEQ -u ARCHIVE_TEST_QUOTA_LINE -u ARCHIVE_TEST_MAX_COPY_KB \
      -u ARCHIVE_TEST_MIN_FREE_KB -u SLURM_JOB_ID \
      ARCHIVE_TEST_ROOT="$root" ARCHIVE_TEST_RUNID="p$ST_N" ARCHIVE_MODE="$mode" EXPECTED_SCRIPT_SHA256="$ST_SELF_SHA" \
      ${1+"$@"} bash "$SELF" > "$ST_LOG" 2>&1
  ST_RC=$?
}

none_archived() { local root="$1" s; for s in "${ALL_SPECS[@]}"; do absent "$(st_dst "$root" "${s%%|*}")" || return 1; done; }
no_stage() { local root="$1" s; for s in "${ALL_SPECS[@]}"; do absent "$(st_dst "$root" "${s%%|*}")$STAGE_SUFFIX" || return 1; done; }
sources_intact() {  # ogni sorgente e' ancora una cartella vera con i suoi file, e il run che c'era gia' su work/ e' intatto
  local root="$1" s c
  for s in "${ALL_SPECS[@]}"; do
    c="${s%%|*}"
    is_realdir "$(st_src "$root" "$c")" || return 1
    [ -f "$(st_src "$root" "$c")/sub/b c.bin" ] || return 1
  done
  [ -f "$root/work/$RUNS_REL/sanity_0310/config.json" ] && [ -f "$root/scratch/$UNIQUE_REL" ] && [ -f "$root/scratch/$RUNS_REL/$ST_DUP_B" ]
}
one_archived() {  # la voce $2 e' una cartella vera nell'archivio con i file uguali alla sorgente, la cartella vuota e la ricevuta
  local root="$1" c="$2" s d
  s=$(st_src "$root" "$c"); d=$(st_dst "$root" "$c")
  is_realdir "$d" || return 1
  same "$s/a.json" "$d/a.json" || return 1
  same "$s/sub/b c.bin" "$d/sub/b c.bin" || return 1
  [ -d "$d/sub/vuota" ] || return 1
  absent "$d$STAGE_SUFFIX" || return 1
  [ "$(head -n 1 "$root/$ST_OUT_REL/$(tag_of "$c").archive.receipt.txt" 2>/dev/null)" = "stato: ARCHIVIATA" ]
}
all_archived() { local root="$1" s; for s in "${ALL_SPECS[@]}"; do one_archived "$root" "${s%%|*}" || return 1; done; }
all_but_last_archived() {  # tutte le voci tranne l'ultima archiviate; l'ultima ne' copiata ne' in copia provvisoria
  local root="$1" i=0 n="${#ALL_SPECS[@]}" s
  for s in "${ALL_SPECS[@]}"; do
    i=$((i+1))
    if [ "$i" -lt "$n" ]; then one_archived "$root" "${s%%|*}" || return 1
    else absent "$(st_dst "$root" "${s%%|*}")" && absent "$(st_dst "$root" "${s%%|*}")$STAGE_SUFFIX" || return 1; fi
  done
}
selection_ok() {  # nelle copie: niente .pt esclusi, niente array del contorno ne' pose_stats.json; il resto si'
  local root="$1" s c d src
  for s in "${ALL_SPECS[@]}"; do
    c="${s%%|*}"; d=$(st_dst "$root" "$c"); src=$(st_src "$root" "$c"); spec_fields "$c"
    case "$SF_RULE" in
      scelti) absent "$d/sub/escluso.pt" && [ -f "$src/sub/escluso.pt" ] || return 1 ;;
      contorno) absent "$d/sogg/sess/data_int16.npy" && absent "$d/sogg/sess/pose_200hz_f16.npy" \
                  && same "$src/sogg/sess/metadata.json" "$d/sogg/sess/metadata.json" \
                  && same "$src/sogg/sess/pose_valid.npy" "$d/sogg/sess/pose_valid.npy" || return 1 ;;
      tutti) same "$src/sub/stati.pt" "$d/sub/stati.pt" || return 1 ;;
    esac
  done
  absent "$root/work/$ARCH_REL/$UNIQUE_REL"
}
twins_skipped() {  # i nove candidati confermati NON sono nella copia; i due diversi ci sono e sono uguali alla sorgente
  local root="$1" t rel
  for t in "${TWIN_CANDIDATES[@]}"; do
    rel="${t%%|*}"
    if [ "$rel" = "$ST_DIFF_1" ] || [ "$rel" = "$ST_DIFF_2" ]; then
      same "$root/scratch/$RUNS_REL/$rel" "$root/work/$ARCH_REL/$RUNS_REL/$rel" || return 1
    else
      absent "$root/work/$ARCH_REL/$RUNS_REL/$rel" || return 1
      [ -d "$root/work/$ARCH_REL/$RUNS_REL/$(dirname "$rel")" ] || return 1
    fi
  done
}
dup_skipped() {  # dei due .pt uguali della stessa voce si e' copiato solo il primo
  same "$1/scratch/$RUNS_REL/$ST_DUP_A" "$1/work/$ARCH_REL/$RUNS_REL/$ST_DUP_A" && absent "$1/work/$ARCH_REL/$RUNS_REL/$ST_DUP_B"
}
unique_copied() { same "$1/scratch/$UNIQUE_REL" "$1/$ST_OUT_REL/ingressi_congelati/$UNIQUE_NAME" && [ "$(head -n 1 "$1/$ST_OUT_REL/$UNIQUE_TAG.receipt.txt" 2>/dev/null)" = "stato: COPIATO" ]; }
log_number() { sed -n "s/.*$1 \([0-9][0-9]*\) kB.*/\1/p" "$ST_LOG" | head -n 1; }   # il numero di kB che segue il testo $1
sel_bytes_of() { listing "$(st_src "$1" "$2")" | select_sizes "$2" | awk '{s += $1} END {printf "%.0f", s + 0}'; }

run_selftest() {
  local sb r V1 V2 V3 TV1 TV2 VL C1 C2 C3 T1 T2 NS best all dkb b rp
  if [ ! -f "$SELF" ] || [ ! -r "$SELF" ]; then echo "AUTOTEST impossibile: lo script non e' un file leggibile ($SELF)"; return 4; fi
  # Un autotest non ne avvia mai un altro: se un controllo saltasse e una prova arrivasse fin qui, si ferma qui.
  if [ "${ARCHIVE_SELFTEST_DEPTH:-0}" != 0 ]; then echo "AUTOTEST dentro un autotest: rifiutato"; return 4; fi
  export ARCHIVE_SELFTEST_DEPTH=1
  sb=$(mktemp -d "$(selftest_base)/archive_selftest.XXXXXX" 2>/dev/null) || sb=$(mktemp -d "/tmp/archive_selftest.XXXXXX") \
    || { echo "AUTOTEST: mktemp fallito (TMPDIR=${TMPDIR:-non impostata})"; return 4; }
  : > "$sb/.radice_autotest"
  ST_PASS=0; ST_FAIL=0; ST_N=0; ST_LOG=""; ST_SELF_SHA=$($SHA_CMD "$SELF" | cut -d' ' -f1)
  NS="${#ALL_SPECS[@]}"
  V1="${ALL_SPECS[0]%%|*}"; V2="${ALL_SPECS[1]%%|*}"; V3="${ALL_SPECS[2]%%|*}"; VL="${ALL_SPECS[$((NS - 1))]%%|*}"
  TV1=$(tag_of "$V1"); TV2=$(tag_of "$V2")
  C1="scaling_300m_20261104"; C2="scaling_49046_20261118"; C3="tokenizer_20261103"; T1=$(tag_of "$C1"); T2=$(tag_of "$C2")
  echo "AUTOTEST in $sb ($(uname -s), bash $BASH_VERSION, $SHA_CMD, mv ${MV_T:-senza -T}, stat ${STAT_SIZE[*]})"
  echo "AUTOTEST dello script con sha256 $ST_SELF_SHA"
  rp="${REAL_PHYS[@]+${REAL_PHYS[*]}}"; echo "AUTOTEST: percorsi fisici delle aree vere su questa macchina: ${rp:-nessuno (le aree non esistono qui)}"

  echo "- 1. percorso normale: dry-run, copy, ripetizioni"
  r="$sb/s1"; st_tree "$r" || { echo "AUTOTEST: albero finto non creato"; return 4; }
  st_run "$r" dry-run; st_rc 0 "dry-run su albero nuovo"
  st_check "dry-run non scrive nulla (nessuna cartella delle ricevute)" absent "$r/$ST_OUT_REL"
  st_check "dry-run non crea l'archivio" absent "$r/work/$ARCH_REL"
  st_check "dry-run: $NS voci da copiare e il file unico" logged "da copiare=$NS archiviate=0 rifiutate=0; file unico da copiare=1"
  st_check "dry-run: nomina i candidati gemelli" logged "candidato gemello: $ST_DIFF_1"
  st_check "dry-run: nomina le copie d'archivio" logged "copia d'archivio su WORK: wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_49046.pt"
  st_check "dry-run: dice lo spazio che resterebbe dopo l'ultima voce" logged "   $VL: "
  best=$(log_number "da copiare fra"); all=$(log_number "gemelli) e")
  st_check "dry-run: i due estremi dei kB da copiare si leggono e sono in ordine" test "${best:-0}" -gt 0 -a "${best:-0}" -lt "${all:-0}"
  st_run "$r" copy; st_rc 0 "copy"
  dkb=$(log_number "in tutto:")
  st_check "copy: i kB copiati si leggono e sono meno di quelli scelti" test "${dkb:-0}" -gt 0 -a "${dkb:-0}" -lt "${all:-0}"
  st_check "copy: tutte le voci archiviate, file uguali, cartella vuota, ricevuta" all_archived "$r"
  st_check "copy: regole rispettate (.pt esclusi, array del contorno e pose_stats.json fuori dalle copie, il resto dentro)" selection_ok "$r"
  st_check "copy: i nove gemelli confermati non sono stati copiati, i due diversi si'" twins_skipped "$r"
  st_check "copy: dei due .pt uguali della stessa voce si e' copiato solo il primo" dup_skipped "$r"
  st_check "copy: il log dice quanti gemelli e quanti doppi" logged "gemelli confermati: 9 file; doppi: 1 file"
  st_check "copy: elenco dei gemelli di $C2 (4 righe)" lines_are "$r/$ST_OUT_REL/$T2.twins" 4
  st_check "copy: elenco dei gemelli di $C1 (1 riga: l'altro candidato e' diverso)" lines_are "$r/$ST_OUT_REL/$T1.twins" 1
  st_check "copy: elenco dei doppi di $C1 (1 riga)" lines_are "$r/$ST_OUT_REL/$T1.doppi" 1
  st_check "copy: elenco dei doppi di $C2 vuoto" lines_are "$r/$ST_OUT_REL/$T2.doppi" 0
  st_check "copy: la ricevuta di $C2 dice quanti file sono gia' su WORK" grep -q "gia' su WORK: 4" "$r/$ST_OUT_REL/$T2.archive.receipt.txt"
  st_check "copy: la ricevuta di $C1 dice il doppio" grep -q "della stessa voce: 1" "$r/$ST_OUT_REL/$T1.archive.receipt.txt"
  st_check "copy: file unico copiato, con la ricevuta" unique_copied "$r"
  st_check "copy: sorgenti intatte e run preesistente intatto" sources_intact "$r"
  st_check "copy: nessuna copia provvisoria rimasta" no_stage "$r"
  st_check "copy: modo della cartella conservato" same_mode "$(st_src "$r" "$C1")/sub" "$(st_dst "$r" "$C1")/sub"
  st_check "copy: data di modifica conservata (la copia non e' piu' nuova)" test ! "$(st_dst "$r" "$C1")/vecchio.txt" -nt "$(st_src "$r" "$C1")/vecchio.txt"
  st_check "copy: data di modifica conservata (la copia non e' piu' vecchia)" test ! "$(st_src "$r" "$C1")/vecchio.txt" -nt "$(st_dst "$r" "$C1")/vecchio.txt"
  st_check "copy: il file di prova ha davvero una data vecchia" test "$r/$ST_OUT_REL/$T1.archive.receipt.txt" -nt "$(st_src "$r" "$C1")/vecchio.txt"
  st_check "copy: le copie d'archivio non sono state riscritte" test ! "$r/work/wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_49046.pt" -nt "$r/.albero_pronto"
  st_check "copy: nemmeno il run che su work c'era gia'" test ! "$r/work/$RUNS_REL/sanity_0310/config.json" -nt "$r/.albero_pronto"
  st_run "$r" copy; st_rc 0 "copy ripetuto: niente da copiare"
  st_check "copy ripetuto lo dice" logged "niente da copiare"
  st_check "copy ripetuto: nessuna fotografia" not_logged "FOTOGRAFIA"
  st_run "$r" dry-run; st_rc 0 "dry-run dopo la copia"
  st_check "dry-run dopo la copia: elenco uguale al manifest" logged "elenco dei file uguale al manifest"
  st_check "dry-run dopo la copia: file unico gia' copiato" logged "COPIATO (ricevuta presente)"
  printf 'scritto dopo\n' > "$(st_dst "$r" "$C2")/intruso.json"
  st_run "$r" dry-run; st_rc 0 "dry-run dopo una scrittura nella cartella archiviata"
  st_check "la scrittura dopo l'archiviazione viene segnalata" logged "non coincide piu' con il manifest"

  echo "- 2. copia alterata nel contenuto alla seconda voce: scoperta; la prima resta archiviata, la terza non parte"
  r="$sb/s2"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=content ARCHIVE_TEST_CORRUPT_AT=2; st_rc 1 "copy con copia alterata (content)"
  st_check "content: scoperta dal confronto degli sha256" logged "DIFFERENZE di contenuto (sha256)"
  st_check "content: la prima voce e' archiviata" one_archived "$r" "$V1"
  st_check "content: la seconda voce non ha il nome definitivo" absent "$(st_dst "$r" "$V2")"
  st_check "content: la copia provvisoria della seconda voce resta per l'ispezione" is_realdir "$(st_dst "$r" "$V2")$STAGE_SUFFIX"
  st_check "content: nessuna ricevuta per la voce alterata" absent "$r/$ST_OUT_REL/$TV2.archive.receipt.txt"
  st_check "content: nessun manifest definitivo per la voce alterata" absent "$r/$ST_OUT_REL/$TV2.source.sha256"
  st_check "content: la terza voce non e' stata copiata" absent "$(st_dst "$r" "$V3")"
  st_check "content: nessuna copia provvisoria della terza voce" absent "$(st_dst "$r" "$V3")$STAGE_SUFFIX"
  st_run "$r" copy; st_rc 1 "copy dopo un tentativo fallito: rifiutato (serve una decisione)"
  st_check "il rifiuto nomina il tentativo non concluso" logged "tentativo non concluso"
  st_check "dopo il rifiuto la terza voce non e' stata copiata" absent "$(st_dst "$r" "$V3")"
  st_run "$r" dry-run; st_rc 1 "dry-run dopo un tentativo fallito: lo segnala"
  st_check "dry-run: la prima voce risulta archiviata" logged "voce $V1: ARCHIVIATA"

  echo "- 3. altre alterazioni della copia o della sorgente durante la copia"
  r="$sb/s3"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=size; st_rc 1 "copy con copia alterata (size)"
  st_check "size: scoperta dal confronto di elenco e dimensioni" logged "DIFFERENZE di elenco o di dimensioni"
  st_check "size: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3b"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=missing; st_rc 1 "copy con un file mancante nella copia"
  st_check "missing: scoperta dal confronto di elenco e dimensioni" logged "DIFFERENZE di elenco o di dimensioni"
  st_check "missing: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3c"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=prestage; st_rc 1 "copy con la cartella provvisoria creata da altri un istante prima"
  st_check "prestage: lo dice e non copia dentro la cartella altrui" logged "FALLITA la creazione di"
  st_check "prestage: la cartella altrui e' rimasta vuota" empty_dir "$(st_dst "$r" "$V1")$STAGE_SUFFIX"
  st_check "prestage: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3d"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=srcchange; st_rc 1 "copy con la sorgente che cambia durante la copia"
  st_check "sorgente cambiata durante la copia: scoperta dal secondo elenco" logged "CAMBIATA durante la copia: copia lasciata"
  st_check "sorgente cambiata durante la copia: nessuna ricevuta" absent "$r/$ST_OUT_REL/$TV1.archive.receipt.txt"
  st_check "sorgente cambiata durante la copia: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3e"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=srcrewrite; st_rc 1 "copy con un file della sorgente riscritto dopo che cp l'ha letto, stessa dimensione"
  st_check "file riscritto: scoperto rileggendo la sorgente" logged "CAMBIATA durante la copia (contenuto"
  st_check "file riscritto: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3f"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=stagelink; st_rc 1 "copy con un link finito dentro la copia"
  st_check "link nella copia: lo dice" logged "LA COPIA contiene link o file speciali"
  st_check "link nella copia: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3g"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=srcdir; st_rc 1 "copy con una cartella comparsa nella sorgente dopo la fotografia"
  st_check "cartella comparsa: scoperta rileggendo l'albero della sorgente" logged "CAMBIATA durante la copia (albero"
  st_check "cartella comparsa: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3h"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=srclink; st_rc 1 "copy con un link comparso nella sorgente dopo la fotografia"
  st_check "link comparso nella sorgente: lo dice" logged "CAMBIATA durante la copia (link o file speciali"
  st_check "link comparso nella sorgente: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3i"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=predst; st_rc 1 "copy con la destinazione creata da altri un istante prima della rinomina"
  st_check "destinazione comparsa: lo dice" logged "la destinazione e' comparsa durante la copia"
  st_check "destinazione comparsa: la copia verificata resta nella cartella provvisoria" is_realdir "$(st_dst "$r" "$V1")$STAGE_SUFFIX"
  st_check "destinazione comparsa: la cartella altrui e' rimasta vuota" empty_dir "$(st_dst "$r" "$V1")"
  st_check "destinazione comparsa: nessuna ricevuta" absent "$r/$ST_OUT_REL/$TV1.archive.receipt.txt"
  r="$sb/s3l"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=twinrewrite "ARCHIVE_ITEMS=$C2"; st_rc 1 "copy con la copia d'archivio riscritta dopo il confronto"
  st_check "copia d'archivio riscritta: lo dice" logged "usata come gemello e' cambiata dopo il confronto"
  st_check "copia d'archivio riscritta: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3l2"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=twinmove "ARCHIVE_ITEMS=$C2"; st_rc 1 "copy con la copia d'archivio diventata un link dopo il confronto"
  st_check "copia d'archivio diventata un link: lo dice" logged "usata come gemello non vale piu' (e' un link)"
  st_check "copia d'archivio diventata un link: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3m"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=afterphoto; st_rc 1 "copy con un file riscritto fra la fotografia e la copia, stessa dimensione"
  st_check "riscritto dopo la fotografia: scoperto dal confronto degli sha256" logged "DIFFERENZE di contenuto (sha256)"
  st_check "riscritto dopo la fotografia: nessuna voce con il nome definitivo" none_archived "$r"
  r="$sb/s3n"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=afterphotosize; st_rc 1 "copy con un file cresciuto fra la fotografia e la copia"
  st_check "cresciuto dopo la fotografia: lo dice prima di copiare" logged "CAMBIATA dopo la fotografia"
  st_check "cresciuto dopo la fotografia: nessuna copia provvisoria" no_stage "$r"

  echo "- 4. file e byte attesi"
  r="$sb/s4"; st_tree "$r"; printf '%s 7 0\n' "$C1" > "$r/attesi.txt"   # la voce finta ha 7 file scelti: 3 di base e 4 .pt (l'ottavo, escluso, non conta)
  st_run "$r" dry-run; st_rc 0 "dry-run con il numero di file atteso giusto"
  printf '%s 9 0\n' "$C1" > "$r/attesi.txt"
  st_run "$r" dry-run; st_rc 1 "dry-run con un numero di file diverso dall'atteso"
  st_check "il rifiuto nomina i file attesi" logged "file scelti, attesi 9"
  st_run "$r" copy; st_rc 1 "copy con un numero di file diverso dall'atteso: nessuna copia"
  st_check "file attesi: nessuna voce copiata" none_archived "$r"
  st_check "file attesi: nemmeno il file unico" absent "$r/$ST_OUT_REL/ingressi_congelati"
  printf '%s 0 7\n' "$C1" > "$r/attesi.txt"
  st_run "$r" dry-run; st_rc 1 "dry-run con byte diversi dall'atteso"
  st_check "il rifiuto nomina i byte attesi" logged "byte scelti, attesi 7"
  r="$sb/s4b"; st_tree "$r"; printf '%s 7 0\n' "$C1" > "$r/attesi.txt"
  st_run "$r" copy ARCHIVE_TEST_CORRUPT=srcshrink "ARCHIVE_ITEMS=$C1"; st_rc 1 "copy con un file della sorgente sparito dopo i controlli iniziali"
  st_check "file sparito: scoperto dalla fotografia" logged "LA SORGENTE ORA HA 6 file"
  st_check "file sparito: nessuna voce copiata" none_archived "$r"
  st_check "file sparito: nessuna copia provvisoria" no_stage "$r"
  r="$sb/s4c"; st_tree "$r"
  b=$(sel_bytes_of "$r" "$C1"); printf '%s 0 %s\n' "$C1" "$b" > "$r/attesi.txt"
  st_run "$r" copy ARCHIVE_TEST_CORRUPT=srcgrow "ARCHIVE_ITEMS=$C1"; st_rc 1 "copy con un file della sorgente cresciuto dopo i controlli iniziali"
  st_check "file cresciuto: scoperto dalla fotografia" logged "LA SORGENTE ORA HA 7 file"
  st_check "file cresciuto: nessuna voce copiata" none_archived "$r"

  echo "- 5. quota: soglia per voce, lettura incerta, tetto, quota che scende durante il job"
  r="$sb/s5"; st_tree "$r"
  st_run "$r" copy "ARCHIVE_TEST_MIN_FREE_KB=1000" "ARCHIVE_TEST_FREE_KB=999"; st_rc 5 "copy con la quota gia' sotto la soglia"
  st_check "lo dice" logged "quota gia' sotto la soglia"
  st_check "si ferma prima di leggere i file" not_logged "FOTOGRAFIA"
  st_check "non ha scritto nulla" absent "$r/$ST_OUT_REL"
  st_run "$r" copy "ARCHIVE_TEST_MIN_FREE_KB=1000" "ARCHIVE_TEST_FREE_KB=$((1000 + dkb))"; st_rc 0 "copy con lo spazio che basta esattamente per tutte le voci"
  st_check "tutte le voci archiviate" all_archived "$r"
  r="$sb/s5a"; st_tree "$r"
  st_run "$r" copy "ARCHIVE_TEST_MIN_FREE_KB=1000" "ARCHIVE_TEST_FREE_KB=$((1000 + dkb - 1))"; st_rc 5 "copy con lo spazio che basta per tutte le voci tranne l'ultima"
  st_check "lo dice" logged "SOGLIA: con i"
  st_check "tutte le voci tranne l'ultima archiviate, l'ultima no" all_but_last_archived "$r"
  st_check "il file unico, che va per primo, e' gia' copiato con la sua ricevuta" unique_copied "$r"
  st_run "$r" copy; st_rc 0 "copy ripetuto con lo spazio: completa l'ultima voce"
  st_check "dopo il secondo tentativo tutte le voci sono archiviate" all_archived "$r"
  st_check "il file unico non e' stato ricopiato" not_logged "COPIA del file unico"
  st_check "il secondo tentativo non ha rifotografato la prima voce" not_logged "FOTOGRAFIA $V1"
  r="$sb/s5b"; st_tree "$r"
  st_run "$r" copy "ARCHIVE_TEST_QUOTA_LINE=/finto [1000] 2000 0 -"; st_rc 1 "copy con la quota fra parentesi quadre (valore inaffidabile)"
  st_check "lo dice" logged "FALLITA la lettura della quota"
  st_check "quota incerta: nessuna voce copiata" none_archived "$r"
  st_run "$r" dry-run "ARCHIVE_TEST_QUOTA_LINE=/finto [1000] 2000 0 -"; st_rc 0 "dry-run con la quota incerta: lo segnala senza fallire"
  st_check "il dry-run dice che copy si fermerebbe" logged "non letta con certezza"
  st_run "$r" dry-run "ARCHIVE_TEST_QUOTA_LINE=/leonardo_work 938170972  1073741824       0       - 1015140       0       0       -"
  st_rc 0 "dry-run con la riga vera di lfs quota delle 17:37 del 16/12 (135.570.852 kB liberi)"
  st_check "legge i kB liberi dalla riga vera" logged "135570852 kB liberi"
  st_run "$r" dry-run "ARCHIVE_TEST_QUOTA_LINE=/leonardo_work/IscrB_WearUsFM"$'\n'"                 938170972  1073741824       0       - 1015140       0       0       -"
  st_rc 0 "dry-run con il percorso lungo che manda a capo la riga di lfs quota"
  st_check "legge i kB liberi anche dalla riga spezzata" logged "135570852 kB liberi"
  st_run "$r" copy "ARCHIVE_TEST_QUOTA_LINE=/leonardo_work 938170972  1073741824       0       - 1015140       0       0       -"
  st_rc 0 "copy con la riga vera di lfs quota"
  st_check "copy con la riga vera: tutte le voci archiviate" all_archived "$r"
  r="$sb/s5c"; st_tree "$r"
  st_run "$r" copy ARCHIVE_TEST_MAX_COPY_KB=1; st_rc 1 "copy oltre il tetto dei kB"
  st_check "lo dice" logged "piu' del tetto di 1 kB"
  st_check "tetto: nessuna voce copiata" none_archived "$r"
  r="$sb/s5d"; st_tree "$r"
  # letture della quota: iniziale, prima della prima voce, prima della seconda (qui scende alla soglia)
  st_run "$r" copy "ARCHIVE_TEST_MIN_FREE_KB=1000" "ARCHIVE_TEST_FREE_KB_SEQ=999999;999999;1000"; st_rc 5 "copy con la quota che scende durante il job"
  st_check "la seconda voce si ferma sulla soglia" logged "SOGLIA: con i"
  st_check "la prima voce era stata archiviata" one_archived "$r" "$V1"
  st_check "la seconda voce non e' stata copiata" absent "$(st_dst "$r" "$V2")"
  st_check "nessuna copia provvisoria della seconda voce" absent "$(st_dst "$r" "$V2")$STAGE_SUFFIX"
  st_run "$r" copy; st_rc 0 "copy ripetuto con la quota tornata: completa le voci mancanti"
  st_check "dopo il secondo tentativo tutte le voci sono archiviate" all_archived "$r"
  st_check "il secondo tentativo non ha rifotografato la prima voce" not_logged "FOTOGRAFIA $V1"
  r="$sb/s5e"; st_tree "$r"
  st_run "$r" copy "ARCHIVE_TEST_MIN_FREE_KB=1000" "ARCHIVE_TEST_FREE_KB_SEQ=999999;x"; st_rc 1 "copy con la quota che non si legge prima della prima voce"
  st_check "lo dice" logged "FALLITA la lettura della quota prima di questa voce"
  st_check "quota illeggibile: nessuna voce copiata" none_archived "$r"
  st_check "quota illeggibile: nessuna copia provvisoria" no_stage "$r"

  echo "- 6. cancello dei job dello storage"
  r="$sb/s6"; st_tree "$r"
  st_run "$r" copy "ARCHIVE_TEST_RUNNING=111|STORAGE-ARCHIVE-20261216-FINTO|RUNNING"; st_rc 3 "copy con un altro job di questa copia in esecuzione: rifiutato"
  st_check "rifiutato prima di scrivere" absent "$r/$ST_OUT_REL"
  st_run "$r" copy "ARCHIVE_TEST_RUNNING=112|STORAGE-RESTORE-SWAP-FINTO"; st_rc 3 "copy con un job del ritorno in esecuzione (stato non dato): rifiutato"
  st_run "$r" copy "ARCHIVE_TEST_RUNNING=116|SCRATCH-PRESERVE-COPY-FINTO|RUNNING"; st_rc 3 "copy con la copia di conservazione della linea 3 in esecuzione: rifiutato"
  st_run "$r" copy "ARCHIVE_TEST_RUNNING=117|STORAGE-ARCHIVE-con|barra|RUNNING"; st_rc 3 "copy con un job dello storage il cui nome contiene la barra verticale: rifiutato"
  st_run "$r" copy ARCHIVE_TEST_RUNNING_FAIL=1; st_rc 3 "copy con la coda che non risponde: rifiutato"
  st_check "coda muta: nessuna voce copiata" none_archived "$r"
  st_run "$r" dry-run "ARCHIVE_TEST_RUNNING=111|STORAGE-ARCHIVE-20261216-FINTO|RUNNING"; st_rc 0 "dry-run con un job dello storage in esecuzione: lo segnala"
  st_check "il dry-run lo nomina" logged "STORAGE-ARCHIVE-20261216-FINTO (RUNNING)"
  st_run "$r" copy "ARCHIVE_TEST_RUNNING=113|CONTRAST-LONG-FINTO|RUNNING;114|STORAGE-ARCHIVE-IN-CODA|PENDING;115|STORAGE-RESTORE-CHIUDE|COMPLETING"
  st_rc 0 "copy con un job estraneo in esecuzione, uno dello storage in coda e uno che sta chiudendo"
  st_check "cancello passato: tutte le voci archiviate" all_archived "$r"

  echo "- 7. destinazioni e sorgenti non previste"
  r="$sb/s7"; st_tree "$r"; mkdir -p "$(st_dst "$r" "$C2")"
  st_run "$r" dry-run; st_rc 1 "dry-run con una destinazione gia' presente senza ricevuta"
  st_check "lo dice" logged "destinazione presente senza la ricevuta"
  st_run "$r" copy; st_rc 1 "copy con una destinazione gia' presente: nessuna copia"
  st_check "destinazione presente: la prima voce non e' stata copiata" absent "$(st_dst "$r" "$V1")"
  st_check "destinazione presente: la cartella altrui e' rimasta vuota" empty_dir "$(st_dst "$r" "$C2")"
  r="$sb/s7b"; st_tree "$r"; mkdir -p "$(dirname "$(st_dst "$r" "$C1")")"; ln -s "$(st_src "$r" "$C1")" "$(st_dst "$r" "$C1")"
  st_run "$r" copy; st_rc 1 "copy con la destinazione che e' un link verso la sorgente"
  st_check "lo dice" logged "la destinazione e' un link"
  st_check "il link e' rimasto un link" is_link "$(st_dst "$r" "$C1")"
  r="$sb/s7c"; st_tree "$r"; mkdir -p "$r/scratch/archivio_altrove"; ln -s "$r/scratch/archivio_altrove" "$r/work/$ARCH_REL"
  st_run "$r" copy; st_rc 1 "copy con la cartella dell'archivio che e' un link verso scratch"
  st_check "lo dice" logged "la cartella dell'archivio e' un link"
  st_check "nulla e' stato scritto dietro il link" empty_dir "$r/scratch/archivio_altrove"
  r="$sb/s7c2"; st_tree "$r"; mkdir -p "$r/work/$ARCH_REL" "$r/scratch/livello_altrove"; ln -s "$r/scratch/livello_altrove" "$r/work/$ARCH_REL/wearusfm_runs"
  st_run "$r" copy; st_rc 1 "copy con un livello dentro l'archivio che e' un link verso scratch"
  st_check "lo dice" logged "un livello dell'archivio e' un link"
  st_check "nulla e' stato scritto dietro il link" empty_dir "$r/scratch/livello_altrove"
  r="$sb/s7d"; st_tree "$r"; mv "$r/work/wearusfm_runs" "$r/scratch/wearusfm_runs_di_work"; ln -s "$r/scratch/wearusfm_runs_di_work" "$r/work/wearusfm_runs"
  st_run "$r" copy; st_rc 1 "copy con la cartella che contiene l'archivio che e' un link verso scratch"
  st_check "lo dice" logged "non e' una cartella vera: $r/work/wearusfm_runs"
  st_check "nulla e' stato scritto dietro il link" absent "$r/scratch/wearusfm_runs_di_work/archivio_scratch_20261216"
  r="$sb/s7e"; st_tree "$r"; mv "$r/scratch/$RUNS_REL/$C3" "$r/scratch/altrove"; ln -s "$r/scratch/altrove" "$r/scratch/$RUNS_REL/$C3"
  st_run "$r" copy; st_rc 1 "copy con una sorgente che e' un link"
  st_check "lo dice" logged "la sorgente e' un link"
  st_check "sorgente link: nessuna voce copiata" none_archived "$r"
  r="$sb/s7f"; st_tree "$r"; mv "$r/scratch/$RUNS_REL/$C3" "$r/scratch/altrove"
  st_run "$r" dry-run; st_rc 1 "dry-run con una sorgente assente"
  st_check "lo dice" logged "sorgente assente o non cartella"
  r="$sb/s7g"; st_tree "$r"; ln -s /dev/null "$r/scratch/$RUNS_REL/$C3/un_link"
  st_run "$r" dry-run; st_rc 1 "dry-run con un link dentro una sorgente"
  st_check "lo dice" logged "link o file speciali dentro la sorgente"
  r="$sb/s7h"; st_tree "$r"; : > "$r/scratch/$RUNS_REL/$C3/con$(printf '\001')controllo"
  st_run "$r" dry-run; st_rc 1 "dry-run con un nome con un carattere di controllo"
  st_check "lo dice" logged "caratteri di controllo o con la barra rovesciata"
  r="$sb/s7i"; st_tree "$r"; : > "$r/scratch/$RUNS_REL/$C3/con\\barra"
  st_run "$r" dry-run; st_rc 1 "dry-run con un nome con la barra rovesciata"
  st_check "lo dice" logged "caratteri di controllo o con la barra rovesciata"
  r="$sb/s7l"; st_tree "$r"; mkdir -p "$r/$ST_OUT_REL"; : > "$r/$ST_OUT_REL/$T1.source.sizes"
  st_run "$r" copy; st_rc 1 "copy con un manifest gia' presente senza la cartella"
  st_check "lo dice" logged "senza la cartella nell'archivio"
  r="$sb/s7m"; st_tree "$r"; rm -rf "$r/scratch/$RUNS_REL/$C3"; mkdir -p "$r/scratch/$RUNS_REL/$C3/solo_cartelle"
  st_run "$r" dry-run; st_rc 1 "dry-run con una sorgente senza file"
  st_check "lo dice" logged "sorgente senza file scelti"
  r="$sb/s7n"; st_tree "$r"; mv "$r/work/wearusfm_runs/results" "$r/scratch/results_di_work"; ln -s "$r/scratch/results_di_work" "$r/work/wearusfm_runs/results"
  st_run "$r" copy; st_rc 1 "copy con la cartella che contiene le ricevute che e' un link verso scratch"
  st_check "lo dice" logged "non e' una cartella vera: $r/work/wearusfm_runs/results"
  st_check "nulla e' stato scritto dietro il link" absent "$r/scratch/results_di_work/storage_archive_20261216"
  r="$sb/s7o"; st_tree "$r"; mkdir -p "$r/scratch/ricevute_altrove"; ln -s "$r/scratch/ricevute_altrove" "$r/$ST_OUT_REL"
  st_run "$r" copy; st_rc 1 "copy con la cartella delle ricevute che e' un link verso scratch"
  st_check "lo dice" logged "la cartella delle ricevute e' un link"
  st_check "nulla e' stato scritto dietro il link" empty_dir "$r/scratch/ricevute_altrove"

  echo "- 8. gemelli: copie d'archivio assenti, link, fuori da work, con altri byte"
  r="$sb/s8"; st_tree "$r"; rm -f "$r/work/wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_49046.pt"
  st_run "$r" copy; st_rc 0 "copy con una copia d'archivio assente: i suoi candidati si copiano"
  st_check "il candidato senza copia d'archivio e' stato copiato" same "$r/scratch/$RUNS_REL/$C2/T100-G-300M-49046/checkpoint.pt" "$r/work/$ARCH_REL/$RUNS_REL/$C2/T100-G-300M-49046/checkpoint.pt"
  st_check "il secondo candidato, uguale al primo, e' un doppio e non si copia" absent "$r/work/$ARCH_REL/$RUNS_REL/$C2/T100-G-300M-49046/checkpoint_postdecay.pt"
  st_check "il log dice quanti gemelli e quanti doppi restano" logged "gemelli confermati: 7 file; doppi: 2 file"
  st_check "gli altri gemelli della stessa voce non sono stati copiati" absent "$r/work/$ARCH_REL/$RUNS_REL/$C2/T100-G-300M-39237/checkpoint.pt"
  r="$sb/s8b"; st_tree "$r"
  mv "$r/work/wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_39237.pt" "$r/scratch/copia_che_sta_su_scratch.pt"
  ln -s "$r/scratch/copia_che_sta_su_scratch.pt" "$r/work/wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_39237.pt"
  st_run "$r" copy; st_rc 0 "copy con una copia d'archivio che e' un link verso scratch: non vale come gemello"
  st_check "lo dice" logged "non utilizzabile (e' un link)"
  st_check "il candidato e' stato copiato" same "$r/scratch/$RUNS_REL/$C2/T100-G-300M-39237/checkpoint.pt" "$r/work/$ARCH_REL/$RUNS_REL/$C2/T100-G-300M-39237/checkpoint.pt"
  r="$sb/s8c"; st_tree "$r"
  mv "$r/work/wearusfm_runs/results/scaling_49046_20261118/archive" "$r/scratch/archivio_che_sta_su_scratch"
  ln -s "$r/scratch/archivio_che_sta_su_scratch" "$r/work/wearusfm_runs/results/scaling_49046_20261118/archive"
  st_run "$r" copy; st_rc 0 "copy con la cartella dell'archivio che e' un link verso scratch: nessun gemello da li'"
  st_check "lo dice" logged "la sua cartella non sta fisicamente sotto WORK"
  st_check "tutti i candidati di quella cartella sono stati copiati" same "$r/scratch/$RUNS_REL/$C1/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt" "$r/work/$ARCH_REL/$RUNS_REL/$C1/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt"
  st_check "il log dice quanti gemelli restano" logged "gemelli confermati: 4 file"
  r="$sb/s8d"; st_tree "$r"
  printf 'wearusfm_runs/results/scaling_49046_20261118/archive/checkpoint_19618.pt 7\n' > "$r/attesi_gemelli.txt"
  st_run "$r" copy; st_rc 0 "copy con una copia d'archivio che non ha i byte attesi: non vale come gemello"
  st_check "lo dice" logged "byte, attesi 7"
  st_check "il candidato e' stato copiato" same "$r/scratch/$RUNS_REL/$C1/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt" "$r/work/$ARCH_REL/$RUNS_REL/$C1/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt"

  echo "- 9. file unico"
  r="$sb/s9"; st_tree "$r"
  printf '%s %s\n' "$(size_of "$r/scratch/$UNIQUE_REL")" "$(sha_of "$r/scratch/$UNIQUE_REL")" > "$r/attesi_unico.txt"
  st_run "$r" copy; st_rc 0 "copy con byte e sha256 del file unico fissati e giusti"
  st_check "file unico copiato" unique_copied "$r"
  r="$sb/s9b"; st_tree "$r"
  printf '%s %s\n' "$(size_of "$r/scratch/$UNIQUE_REL")" "0000000000000000000000000000000000000000000000000000000000000000" > "$r/attesi_unico.txt"
  st_run "$r" copy; st_rc 1 "copy con lo sha256 del file unico diverso da quello fissato"
  st_check "lo dice" logged "atteso 0000000000000000000000000000000000000000000000000000000000000000"
  st_check "file unico non copiato" absent "$r/$ST_OUT_REL/ingressi_congelati/$UNIQUE_NAME"
  st_check "nessuna voce copiata" none_archived "$r"
  st_check "si ferma prima della fotografia" not_logged "FOTOGRAFIA"
  r="$sb/s9c"; st_tree "$r"; printf '7 %s\n' "$(sha_of "$r/scratch/$UNIQUE_REL")" > "$r/attesi_unico.txt"
  st_run "$r" dry-run; st_rc 1 "dry-run con i byte del file unico diversi da quelli fissati"
  st_check "lo dice" logged "byte, attesi 7"
  r="$sb/s9d"; st_tree "$r"; mkdir -p "$r/$ST_OUT_REL/ingressi_congelati"; : > "$r/$ST_OUT_REL/ingressi_congelati/$UNIQUE_NAME"
  st_run "$r" copy; st_rc 1 "copy con una copia del file unico gia' presente senza ricevuta"
  st_check "lo dice" logged "copia presente senza una ricevuta valida"
  st_check "la copia altrui non e' stata sovrascritta" test ! -s "$r/$ST_OUT_REL/ingressi_congelati/$UNIQUE_NAME"
  r="$sb/s9e"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=uniquecorrupt; st_rc 1 "copy con la copia del file unico alterata"
  st_check "lo dice" logged "LA COPIA ha sha256"
  st_check "file unico alterato: nessuna ricevuta" absent "$r/$ST_OUT_REL/$UNIQUE_TAG.receipt.txt"
  st_check "file unico alterato: nessuna voce copiata" none_archived "$r"

  echo "- 10. identita' del file, sottoinsiemi, uso non valido"
  r="$sb/s10"; st_tree "$r"
  st_run "$r" copy EXPECTED_SCRIPT_SHA256=0000; st_rc 2 "copy con uno sha256 atteso diverso"
  st_check "sha256 diverso: nessuna voce copiata" none_archived "$r"
  st_run "$r" copy EXPECTED_SCRIPT_SHA256=; st_rc 2 "copy senza lo sha256 atteso"
  st_run "$r" dry-run ARCHIVE_ITEMS=non_in_elenco; st_rc 2 "voce fuori dall'elenco chiuso"
  st_run "$r" dry-run "ARCHIVE_ITEMS=w1cal:non_in_elenco"; st_rc 2 "una voce buona e una fuori dall'elenco"
  st_run "$r" dry-run "ARCHIVE_ITEMS=w1cal:w1cal"; st_rc 2 "voce ripetuta"
  st_run "$r" copy "ARCHIVE_ITEMS=w1cal:sanity_0410"; st_rc 0 "copy di un sottoinsieme"
  st_check "sottoinsieme: w1cal archiviata" one_archived "$r" w1cal
  st_check "sottoinsieme: sanity_0410 archiviata" one_archived "$r" sanity_0410
  st_check "sottoinsieme: le altre voci no" absent "$(st_dst "$r" "$C1")"
  st_check "sottoinsieme: il file unico no" absent "$r/$ST_OUT_REL/ingressi_congelati"
  st_run "$r" copy "ARCHIVE_ITEMS=$UNIQUE_NAME"; st_rc 0 "copy del solo file unico"
  st_check "solo file unico: copiato" unique_copied "$r"
  st_check "solo file unico: nessun'altra voce" absent "$(st_dst "$r" "$C1")"
  st_run "$r" copy; st_rc 0 "copy di tutto dopo i sottoinsiemi: completa"
  st_check "dopo i sottoinsiemi tutte le voci sono archiviate" all_archived "$r"
  ARCHIVE_MODE=non-esiste bash "$SELF" > "$sb/log.modo" 2>&1; ST_RC=$?; ST_LOG="$sb/log.modo"; st_rc 2 "modo non valido"
  st_check "write_new non sovrascrive un file che esiste gia'" write_new_refuses "$sb/scritto_una_volta.txt"

  echo "- 11. segnali e cambi fra la rinomina e la ricevuta"
  r="$sb/s11"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=sigterm; st_rc 0 "copy con un SIGTERM fra la rinomina e la ricevuta: ignorato"
  st_check "tutte le voci archiviate, ognuna con la ricevuta" all_archived "$r"
  r="$sb/s11b"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=kill; st_rc 137 "copy ucciso (SIGKILL) fra la rinomina e la ricevuta"
  st_check "la cartella ha il nome definitivo ma non la ricevuta" absent "$r/$ST_OUT_REL/$TV1.archive.receipt.txt"
  st_run "$r" dry-run; st_rc 1 "dry-run dopo l'interruzione: la voce senza ricevuta e' rifiutata"
  st_check "lo dice" logged "destinazione presente senza la ricevuta"
  st_run "$r" copy; st_rc 1 "copy dopo l'interruzione: nessuna copia finche' qualcuno non decide"
  st_check "dopo l'interruzione la seconda voce non e' stata copiata" absent "$(st_dst "$r" "$V2")"
  r="$sb/s11c"; st_tree "$r"; st_run "$r" copy ARCHIVE_TEST_CORRUPT=afterrename; st_rc 1 "copy con un file cambiato subito dopo la rinomina"
  st_check "lo dice" logged "ELENCO FINALE diverso dal manifest"
  st_check "nessuna ricevuta per quella voce" absent "$r/$ST_OUT_REL/$TV1.archive.receipt.txt"
  st_check "la seconda voce non e' stata copiata" absent "$(st_dst "$r" "$V2")"

  echo "- 12. cartella di prova e aree vere"
  r="$sb/s12"; mkdir -p "$r"
  st_run "$r" dry-run; st_rc 2 "cartella di prova senza il segnaposto"
  r="$sb/s12b"; st_tree "$r"
  ARCHIVE_TEST_ROOT=relativa ARCHIVE_MODE=dry-run bash "$SELF" > "$sb/log.rel" 2>&1; ST_RC=$?; ST_LOG="$sb/log.rel"; st_rc 2 "cartella di prova con un percorso relativo"
  ARCHIVE_TEST_ROOT="$r" SLURM_JOB_ID=1 ARCHIVE_MODE=dry-run bash "$SELF" > "$sb/log.slurm" 2>&1; ST_RC=$?; ST_LOG="$sb/log.slurm"; st_rc 2 "cartella di prova dentro un job SLURM"
  env -u SLURM_JOB_ID -u ARCHIVE_TEST_ROOT ARCHIVE_MODE=copy EXPECTED_SCRIPT_SHA256="$ST_SELF_SHA" bash "$SELF" > "$sb/log.fuori" 2>&1; ST_RC=$?; ST_LOG="$sb/log.fuori"
  st_rc 2 "copy sui dati veri fuori da un job SLURM"
  st_check "un percorso scritto sotto /leonardo e' riconosciuto come area vera" in_real_areas /leonardo_work/qualcosa
  st_check "un link verso un'area vera con un altro prefisso fisico e' riconosciuto" real_alias "$sb"
  st_check "la cartella dell'autotest non e' un'area vera" not_real "$sb"
  st_check "TMPDIR nelle aree vere: l'autotest userebbe /tmp" test "$(TMPDIR=/leonardo_scratch/large/x selftest_base)" = /tmp
  st_check "TMPDIR che non esiste: l'autotest userebbe /tmp" test "$(TMPDIR="$sb/non_esiste" selftest_base)" = /tmp
  st_check "TMPDIR normale: l'autotest la usa" test "$(TMPDIR="$sb" selftest_base)" = "$sb"
  if [ -d /leonardo_work ]; then  # solo sul cluster: una cartella di prova che porta alle aree vere attraverso un link (sola lettura)
    r="$sb/s12v"; mkdir -p "$r/scratch"; : > "$r/.cartella_di_prova"; ln -s /leonardo_work "$r/work"
    st_run "$r" dry-run; st_rc 2 "cartella di prova con un link verso le aree vere: rifiutata"
    st_check "il rifiuto lo dice" logged "porta alle aree vere"
    rm -f -- "$r/work"
    st_check "TMPDIR dentro le aree vere (cartella che esiste): l'autotest userebbe /tmp" test "$(TMPDIR=/leonardo_work selftest_base)" = /tmp
  fi
  if [ -d "$REAL_S_ROOT" ]; then  # solo sul cluster: lo stesso per lo scratch vero (sola lettura)
    r="$sb/s12w"; mkdir -p "$r/work"; : > "$r/.cartella_di_prova"; ln -s "$REAL_S_ROOT" "$r/scratch"
    st_run "$r" dry-run; st_rc 2 "cartella di prova con un link verso lo scratch vero: rifiutata"
    rm -f -- "$r/scratch"
  fi

  echo "AUTOTEST: $ST_PASS controlli riusciti, $ST_FAIL falliti"
  if [ "$ST_FAIL" -ne 0 ]; then echo "AUTOTEST FALLITO: cartella lasciata per l'ispezione: $sb"; return 4; fi
  case "$sb" in */archive_selftest.*) if [ -f "$sb/.radice_autotest" ]; then rm -rf -- "$sb"; fi ;; esac
  return 0
}

# ------------------------------------------------------------------------------------------------------------ principale

TEST=0
if [ "$MODE" = selftest ]; then run_selftest; exit $?; fi

SPECS=(); DO_UNIQUE=0
if [ -n "${ARCHIVE_ITEMS:-}" ]; then
  _rest="${ARCHIVE_ITEMS//:/,},"   # i due punti valgono come la virgola (servono con `sbatch --export`)
  while [ -n "$_rest" ]; do
    _want="${_rest%%,*}"; _rest="${_rest#*,}"
    [ -n "$_want" ] || continue
    if [ "$_want" = "$UNIQUE_NAME" ]; then
      if [ "$DO_UNIQUE" = 1 ]; then echo "ARCHIVE_ITEMS: voce ripetuta: $_want"; exit 2; fi
      DO_UNIQUE=1; continue
    fi
    _hit=""
    for _s in "${ALL_SPECS[@]}"; do if [ "${_s%%|*}" = "$_want" ]; then _hit="$_s"; fi; done
    if [ -z "$_hit" ]; then echo "ARCHIVE_ITEMS: voce fuori dall'elenco chiuso: $_want"; exit 2; fi
    for _s in ${SPECS[@]+"${SPECS[@]}"}; do if [ "$_s" = "$_hit" ]; then echo "ARCHIVE_ITEMS: voce ripetuta: $_want"; exit 2; fi; done
    SPECS[${#SPECS[@]}]="$_hit"
  done
  if [ "${#SPECS[@]}" -lt 1 ] && [ "$DO_UNIQUE" = 0 ]; then echo "ARCHIVE_ITEMS senza voci"; exit 2; fi
  # Le voci scelte si copiano sempre nell'ordine dell'elenco chiuso, non in quello in cui sono scritte.
  _ordered=()
  for _s in "${ALL_SPECS[@]}"; do for _x in ${SPECS[@]+"${SPECS[@]}"}; do if [ "$_x" = "$_s" ]; then _ordered[${#_ordered[@]}]="$_s"; fi; done; done
  SPECS=(${_ordered[@]+"${_ordered[@]}"})
else
  SPECS=("${ALL_SPECS[@]}"); DO_UNIQUE=1
fi

if [ -n "${ARCHIVE_TEST_ROOT:-}" ]; then
  if [ -n "${SLURM_JOB_ID:-}" ]; then echo "ARCHIVE_TEST_ROOT non e' ammesso dentro un job SLURM: nessuna operazione"; exit 2; fi
  case "$ARCHIVE_TEST_ROOT" in /*) ;; *) echo "ARCHIVE_TEST_ROOT deve essere un percorso assoluto"; exit 2 ;; esac
  case "$ARCHIVE_TEST_ROOT" in *..*) echo "ARCHIVE_TEST_ROOT con '..'"; exit 2 ;; esac
  if [ ! -f "$ARCHIVE_TEST_ROOT/.cartella_di_prova" ]; then echo "ARCHIVE_TEST_ROOT senza il segnaposto .cartella_di_prova"; exit 2; fi
  # Nemmeno attraverso un link: la cartella di prova e le sue parti non devono portare fisicamente alle aree vere, e i
  # livelli usati dalle prove (che scrivono e cancellano) devono stare fisicamente dentro la cartella di prova.
  _tp=$(phys "$ARCHIVE_TEST_ROOT")
  if [ -z "$_tp" ]; then echo "ARCHIVE_TEST_ROOT non si legge: nessuna operazione"; exit 2; fi
  for _d in "$ARCHIVE_TEST_ROOT" "$ARCHIVE_TEST_ROOT/scratch" "$ARCHIVE_TEST_ROOT/work" "$ARCHIVE_TEST_ROOT/scratch/wearusfm_runs" \
            "$ARCHIVE_TEST_ROOT/scratch/$RUNS_REL" "$ARCHIVE_TEST_ROOT/scratch/data/processed" "$ARCHIVE_TEST_ROOT/work/wearusfm_runs" \
            "$ARCHIVE_TEST_ROOT/work/$RUNS_REL" "$ARCHIVE_TEST_ROOT/work/$ARCH_REL" "$ARCHIVE_TEST_ROOT/work/wearusfm_runs/results" \
            "$ARCHIVE_TEST_ROOT/work/$OUT_REL" "$ARCHIVE_TEST_ROOT/scratch/$(dirname "$UNIQUE_REL")"; do
    if in_real_areas "$_d"; then echo "ARCHIVE_TEST_ROOT porta alle aree vere: $_d: nessuna operazione"; exit 2; fi
    _p=$(phys "$_d")
    case "$_p/" in /|"$_tp"/*) ;; *) echo "ARCHIVE_TEST_ROOT: $_d porta fuori dalla cartella di prova ($_p): nessuna operazione"; exit 2 ;; esac
  done
  for _s in ${SPECS[@]+"${SPECS[@]}"}; do
    spec_fields "${_s%%|*}"
    _p=$(phys "$ARCHIVE_TEST_ROOT/scratch/$SF_REL")
    case "$_p/" in /|"$_tp"/*) ;; *) echo "ARCHIVE_TEST_ROOT: la sorgente ${_s%%|*} porta fuori dalla cartella di prova ($_p): nessuna operazione"; exit 2 ;; esac
  done
  S="$ARCHIVE_TEST_ROOT/scratch"; W="$ARCHIVE_TEST_ROOT/work"; TEST=1
  MAX_COPY_KB="${ARCHIVE_TEST_MAX_COPY_KB:-$MAX_COPY_KB}"   # solo nella cartella finta: per provare il tetto dei kB
  MIN_FREE_KB="${ARCHIVE_TEST_MIN_FREE_KB:-0}"              # solo nella cartella finta: soglia della prova
  UNIQUE_BYTES=0; UNIQUE_SHA=""                             # solo nella cartella finta: i valori veri non valgono
  if [ -f "$ARCHIVE_TEST_ROOT/attesi_unico.txt" ]; then read -r UNIQUE_BYTES UNIQUE_SHA < "$ARCHIVE_TEST_ROOT/attesi_unico.txt"; fi
else
  S="$REAL_S_ROOT"
  W="$REAL_W_ROOT"
fi
ARCH="$W/$ARCH_REL"
OUT="$W/$OUT_REL"
ATT="$OUT/tentativi/$RUNID"

if [ -f "$SELF" ] && [ -r "$SELF" ]; then SELF_SHA=$($SHA_CMD "$SELF" | cut -d' ' -f1); else SELF_SHA="non disponibile (script letto da stdin)"; fi

echo "modo: $MODE; voci scelte: ${#SPECS[@]} su ${#ALL_SPECS[@]}; file unico: $DO_UNIQUE; da $S a $ARCH (stessi percorsi sotto le due radici); ricevute in $OUT"
echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $SELF_SHA"
_rp="${REAL_PHYS[@]+${REAL_PHYS[*]}}"; echo "percorsi fisici delle aree vere su questa macchina: ${_rp:-nessuno (le aree non esistono qui)}"

# Identita' del file: copy gira solo se il file eseguito e' quello approvato.
if [ -n "${EXPECTED_SCRIPT_SHA256:-}" ] && [ "$SELF_SHA" != "$EXPECTED_SCRIPT_SHA256" ]; then
  echo "=== lo script eseguito ha sha256 $SELF_SHA, atteso $EXPECTED_SCRIPT_SHA256: nessuna operazione ==="; exit 2
fi
if [ "$MODE" != dry-run ] && [ -z "${EXPECTED_SCRIPT_SHA256:-}" ]; then
  echo "=== $MODE richiede EXPECTED_SCRIPT_SHA256 (sha256 del file approvato): nessuna operazione ==="; exit 2
fi
# La copia vera legge e scrive decine di GiB: solo dentro un job SLURM, mai sul nodo di login.
if [ "$TEST" = 0 ] && [ "$MODE" != dry-run ] && [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "=== $MODE sui dati veri gira solo dentro un job SLURM: nessuna operazione ==="; exit 2
fi

if [ "$TEST" = 0 ] && [ "$MODE" != dry-run ]; then
  # Qui lo script e' un file leggibile: lo sha256 calcolato sopra coincide con quello atteso.
  echo "--- autotest in cartella finta: stesso file, stesse funzioni, strumenti di questo nodo (TMPDIR=${TMPDIR:-non impostata})"
  if ! env -u ARCHIVE_ITEMS -u ARCHIVE_TEST_ROOT -u SLURM_JOB_ID ARCHIVE_MODE=selftest bash "$SELF"; then
    echo "=== AUTOTEST FALLITO: nessuna operazione sui dati veri ==="; exit 4
  fi
fi

DEST_PROBLEM=""; A_LIST=(); USABLE=()
echo "--- quota di progetto di WORK prima (kB usati, limite)"; quota_line
case "$MODE" in
  dry-run) main_dryrun; rc=$? ;;
  copy)    main_copy; rc=$? ;;
esac
echo "--- quota di progetto di WORK dopo"; quota_line
exit "$rc"
