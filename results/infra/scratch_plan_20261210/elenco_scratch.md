# Che cosa c'è su `$SCRATCH` per il progetto e come si riottiene

Claude, 10/12/2026. Perimetro: `/leonardo_scratch/large/userexternal/sbenatti/{data,wearusfm_runs,external}`, 1.913,6 GiB e 247.147
file alle letture del 04/12 (`../scratch_refresh_20261204/LEGGIMI.md`). **Oggi non ho potuto rileggere nulla su Leonardo** (nodi di
login chiusi): dimensioni e date sono quelle del 04/12.

Come è fatto l'elenco: quattro agenti in sola lettura hanno classificato le voci dai documenti del repo (script di scaricamento e di
ingest, `docs/decisioni.md`, registro, ricevute); un quinto ha cercato errori nelle loro classi. I rapporti interi, con le prove
riga per riga, sono in `rapporti_agenti/`. Dove ho ricontrollato io una cosa sul file la segno con ✔; il resto vale come «scritto
nei documenti», non come lettura sul cluster. Le dimensioni sono GiB (MiB di `du` diviso 1.024).

**Quando rischia.** La guida CINECA cancella i file «not accessed for more than 40 days»; nella tabella delle aree la stessa
pagina scrive però «files older than 40 days are deleted», senza dire di quale data parla. Il 04/12 l'accesso più vecchio era del
12/11 (giorno dell'ultimo giro di `touch`): ciò che nessun job ha letto da allora è esposto **dal 22/12**.

- **Se conta l'accesso** (è quello che dice il testo della guida): i file letti dai job restano vivi da soli.
- **Se contasse la data di modifica**: sarebbero esposti **dal 15/12** `finetune15_20261105` (modifica del 05/11), dal 22/12 anche
  il processato in uso e `pose_stats.json` (modifica del 12/11), dal 28/12 SEEDS (modifica più vecchia del 18/11).

Quale data usi davvero la procedura non lo sappiamo: è una delle domande per CINECA. Le date sono quelle del 04/12. Alla
riapertura `letture_leonardo_2.sh` rilegge quelle delle nove cartelle del job (sezione 4) e dei run (sezione 1); per le altre voci
non c'è una lettura preparata, perché una passata completa su `data/` è troppo pesante per il nodo di login.

## A. Tornano su `$WORK` con il job di copia: 34,8 GiB, 911 file

Sono le nove cartelle a cui il codice arriva da `$WORK` attraverso un link: se `$SCRATCH` le cancella, quei percorsi restano vuoti.
Nessuna ha un'altra copia.

| Cartella (sotto `wearusfm_runs/results/`) | GiB | File | Linea | Rifarla vorrebbe dire | Chi la legge |
|---|---|---|---|---|---|
| `contrastive_targets_20261118` | 7,6 | 275 | 3 | ripetere audit, calibrazione e benchmark (tetto della fase 18 GPU-ore) | **i job dei training `CONTRAST-LONG-*-20261203` controllano `audit.json` per sha256 passando dal percorso di `$WORK`** ✔ (`contrastive_long_evidence.py`, riga 213, sul ramo della campagna) |
| `contrastive_common_diagnostics_20261118` | 3,5 | 129 | 3 | ripetere i diagnostici (preventivo: al massimo 6 GPU-ore) | nessun lettore corrente trovato |
| `contrastive_preflight_20261118_bf16` | 2,6 | 76 | 3 | ripetere il preflight | nessuno trovato |
| `contrastive_preflight_20261118_mmap` | 0,4 | 19 | 3 | ripetere il preflight | nessuno trovato |
| `finetune15_20261105` | 2,6 | 110 | 2 (EPN15) | ripetere i 24 fit: 197,3 GPU-ore | nessuno trovato; `consolidation_finetune15.py` la nomina |
| `passo6/step2c_1410` | 12,9 | 201 | ottobre | rifare le estrazioni dai checkpoint di 2C, che stanno su `$WORK` (costo delle estrazioni non scritto; i training 2C erano costati 2,5 GPU-ore) | `spectral_diagnostic.sbatch`, catene 2C (storici) |
| `passo6/step1_downstream_0910` | 2,3 | 37 | ottobre | rifare le estrazioni (costo non scritto) | `spectral_diagnostic.sbatch`, `branch_pilot_cpu.sbatch` (storici) |
| `passo6/step1_random_20261014_r3` | 1,6 | 23 | ottobre | rifare le estrazioni | nessuno trovato |
| `passo6/step2a_20261014` | 1,3 | 41 | ottobre | rifare le estrazioni | nessuno trovato |

Nota onesta: il registro del 05/11 chiamava le quattro cartelle di `passo6` «dati derivati, rigenerabili solo con calcolo». Sono
nel job perché hanno un link su `$WORK` e perché rifarle richiede codice e checkpoint di ottobre; se preferisci risparmiare 18,1 GiB
si tolgono con `RESTORE_ITEMS` (decisione tua).

## B. Checkpoint dei training in `wearusfm_runs/runs`: 118,4 GiB, 462 file. Serve una decisione

È la scoperta più importante della classificazione: quasi tutti i checkpoint dei training stanno **solo** qui e non si riottengono
senza ripetere i training. L'elenco viene dai percorsi citati nei documenti, non da un `ls`: il peso run per run non è scritto da
nessuna parte e va letto alla riapertura (`letture_leonardo_2.sh`, sezione 1).

| Run | Linea | Copia su `$WORK` | Nota |
|---|---|---|---|
| `consolidation_20261104` (30M T100-G fino a 49.046) | 2 e 1 | sì, i quattro passi protetti 19.618, 30.000, 39.237, 49.046 ✔ (`continuation_plan.json`) | il resto del run (stato, log) no; 25,28 GPU-ore |
| `scaling_49046_20261118` (300M, 39.237 e 49.046) | 1 | sì, i due checkpoint nell'archivio, 4,67 GB l'uno ✔ (`archive_plan.json`) | il resto del run no |
| `scaling_300m_20261104` (300M a 5.000, continuazioni v1-v3) | 1 | solo il 19.618 della v3 ✔ (`archive_plan.json`) | **300M a 5.000 senza copia**; tetto della continuazione 59 GPU-ore |
| `tokenizer_20261103` (T100-G, T100-L, T25-L) | 3 | T100-G 19.618 sì (da confermare) | T100-L e T25-L senza copia |
| `logsquare_20261105` (T100-LQ) | 3 | no | serve a rifare le cache `logsquare_evaluation_*` |
| `pilot_obiettivi` (4 tronchi a 49.046, 4 rami) | ottobre | no | 48 GPU-ore prenotate per tronco |
| `pilot_posa` (R3c, B19618) | ottobre | no | serve a rifare `pilot_posa`, `pose_slots` |
| `w1arm`, `w1cal`, `sanity_0410` | ottobre | no | servono a rifare le rispettive cache di feature |
| `step1_ab_0810` (i quattro teacher dell'A/B dello step 1) | ottobre | no | nessuna cache associata trovata |
| `tokenizer_20261102`, `logsquare_20261104` (fallito), collaudi (`w1cat_1510`, `w1gd_1410`, `w1pf_1510`, `w1_psd_0710`, `step1_smoke_0710`, `rvq_diag_channel_0410`, `infra1_ddp_1210`, `*_collaudo`) | varie | no | probabilmente sacrificabili: lo conferma ogni linea |

Che cosa propongo: alla riapertura leggo l'elenco con i pesi; GPT e le linee dicono quali checkpoint devono sopravvivere; quelli
tornano su `$WORK` con un secondo job (lo stesso script con un tipo di voce in più, «copia d'archivio senza link»: circa un'ora di
lavoro e di prove, non fatta oggi). Tutta la cartella non entra: 118,4 + 34,8 GiB contro 124,5 liberi il 04/12.

## C. Piccole copie uniche: circa 0,16 GiB. Bastano letture, niente job

| Voce | Peso | Perché conta |
|---|---|---|
| `data/processed/emg2pose_pose/pose_stats.json` | 7.377 byte | ingresso congelato delle sei celle `CONTRAST-LONG`, controllato per sha256 (`757f2aee…`) ✔; rigenerato avrebbe uno sha diverso (`generated_unix`) ✔ |
| `wearusfm_runs/logs` | 1 MiB | c'è il log del job di copia del 02/12 (non è nel repo) con un digest sha256 per cartella, cioè lo sha256 dell'elenco di `sha256sum`: dice se una copia è identica, non quale file differisce; e i log di D3 |
| `wearusfm_runs/results/pose_temponet_diag_20261123` | 38 MiB | stati `.pt` di D3 (JSON e log sono già nel repo); 2,39 GPU-ore per rifarli |
| `wearusfm_runs/rami_diagnostica_20261021` | 65 MiB | rapporti delle sonde del 21/10, nessuna copia trovata |
| `wearusfm_runs/baseline_td_20261023` | 55 MiB | rapporti p1/p2 della baseline classica, nessuna copia trovata |
| due log `CONTRAST-LONG-checkout-20261203_*` | 2 file | della linea 3 |

Proposta: alla riapertura li copio sul Mac (sono letture; il disco del Mac ha circa 9 GiB liberi).

## D. Corpus processato, `data/processed`: 363,9 GiB. Si rigenera, ma non uguale

Lo leggono i training in corso (accessi fino al 29/11 nel campione del 04/12). Se la procedura guarda l'accesso, la parte in uso
resta viva da sola e quella che nessuno legge dal 12/11 è esposta dal 22/12; se guardasse la modifica sarebbe esposto tutto dal
22/12. Perderne anche solo una parte rompe `manifest-v1`. Si rifà dai grezzi con i job di ingest (2 CPU, 0 GPU; circa 15 ore di
job in tutto, sommando la colonna qui sotto), **ma**: i grezzi stanno anch'essi solo su `$SCRATCH` (tranne Zhang), e per sei
dataset i sidecar riscritti dal controllo di qualità avrebbero una data nuova, quindi uno sha256 diverso da quello fissato in
`manifest-v1`: il loader si fermerebbe e servirebbe un manifest nuovo, cioè una decisione. È il motivo principale per chiedere
spazio su `$WORK`.

| Dataset | GiB | Ingest misurato | Nota |
|---|---|---|---|
| `emg2qwerty` | 149,0 | 1 h 33 + scrittura QC 1 h 42 | sidecar non identici a `manifest-v1` |
| `emg2pose` | 91,4 | 3 h 33 + scrittura QC 3 h 40 | come sopra |
| `hyser` | 71,2 | 1 h 26 | come sopra |
| `kaifosh` | 13,7 | 8 min | solo EMG, senza etichette |
| `emg2pose_pose` | 12,0 | 1 h 57 (3,9 core-ore) | `pose_stats.json` vedi C |
| `ninapro_db10` | 8,6 | 7 min | grezzo da Harvard Dataverse ✔ |
| `ninapro_db2`, `db6`, `db7` | 4,6 / 4,2 / 2,2 | 4-6 min l'uno | |
| `ninapro_db3`, `db4`, `db8` | 1,2 / 1,2 / 1,8 | 1-2 min l'uno | sidecar non identici a `manifest-v1` |
| `zhang2026` | 2,7 | 18 min | l'unico con i grezzi su `$WORK` |

## E. Grezzi pubblici, `data/raw`: 1.119,7 GiB. Si riscaricano

Nessuno è stato letto dopo il 12/11: sono tutti esposti dal 22/12. Unica copia su `$SCRATCH` per dieci voci su dodici (per sette
dataset gli originali su `$WORK` sono stati tolti il 04/10; emg2pose, emg2qwerty e Hyser sono stati scaricati direttamente lì).
Fanno eccezione `epn612` (lo zip è stato spostato il 06/11, l'estratto che il codice legge è su `$WORK`) e `neurorvq_checkpoint`
(copia identica in `$WORK/models`).

**Attenzione agli script di scaricamento: molti scrivono ancora in `$WORK/data/raw`** e non vanno rilanciati così come sono.
`download_small_public.sbatch` scarica anche il tar di emg2qwerty (287 GiB) in `$WORK` ✔, e `download_physionet.sbatch` scarica
GRABMyo in `$WORK` prima di Hyser ✔: lanciati interi riempirebbero la quota di `$WORK`. Lo stesso controllo va fatto su
`download_kaifosh`, `download_camargo` e `download_putemg` prima di riusarli.

| Dataset | GiB | Da dove, con che cosa |
|---|---|---|
| `emg2pose` | 431,0 | S3 pubblico di Meta, `download_emg2pose_full.sbatch` (un tar; riprende il parziale, limite 4 h per job) |
| `emg2qwerty` | 287,2 | S3 pubblico di Meta, `download_emg2qwerty.sbatch` |
| `ninapro` (DB1-DB8, DB10) | 171,1 | ninapro.hevs.ch, `download_ninapro.sbatch`; DB10 da Harvard Dataverse, `download_db10.sbatch` (78 GB in circa 1 h il 01/10) |
| `hyser` | 142,8 | bucket S3 di PhysioNet, `download_physionet.sbatch` |
| `kaifosh_discrete_gestures` | 31,1 | S3 pubblico di Meta, `download_kaifosh.sbatch` |
| `camargo2021` | 22,6 | Mendeley Data, `download_camargo.sbatch` (URL fissati nello script, non riprovati) |
| `putemg` | 9,8 | WebDAV pubblico, `download_putemg.sbatch` |
| `grabmyo` | 9,4 | bucket S3 di PhysioNet, `download_physionet.sbatch` |
| `camargo2021_emg_only` | 5,9 | non si scarica: si riestrae dagli zip di `camargo2021`; la versione convertita che serve all'ingest è su `$WORK` |
| `epn612` | 5,1 | Zenodo, `download_small_public.sbatch`; l'estratto che il codice legge è su `$WORK` |
| `capgmyo` | 2,7 | figshare, `download_small_public.sbatch` |
| `neurorvq_checkpoint` | 0,95 | già su `$WORK/models` (stessi sha256 il 06/11) e su HuggingFace |

`external/NeuroRVQ_926e770` (4 MiB): clone del repo pubblico al commit 926e770; la parte EMG è in `third_party/neurorvq/`.

## F. Benchmark SEEDS, `data/external_benchmarks`: 55,6 GiB. Si riscarica

Tre nodi OSF, 5.880 file. Si rifà con `scripts/seeds_download.py` (ramo `origin/claude/seeds-ratelimit-20261202`) contro il manifest
congelato; OSF limita la velocità (la ripresa del 02/12: 1 h 34 per 4.624 file). Ultimo accesso 02/12: esposto dall'11/01 se
conta l'accesso, dal 28/12 se contasse la modifica (la più vecchia è del 18/11).

## G. Cache e feature che si rifanno con calcolo: circa 171 GiB

Si rigenerano dai checkpoint. **Quasi tutte dipendono da checkpoint della sezione B**: se spariscono quelli, non si rifanno più.

| Voce (sotto `wearusfm_runs/`) | GiB | Linea | Si rifà da | Costo scritto |
|---|---|---|---|---|
| `results/tokenizer_evaluation_20261103` | 22,9 | 3 | `runs/tokenizer_20261103` | 1,52 + 3,58 GPU-ore |
| `results/scaling_300m_20261104` | 20,0 | 1 | le cache di `evaluation19618_v1`: dal checkpoint 19.618 archiviato su `$WORK`. Log e ricevute delle continuazioni v1-v3 non si rifanno: le evidenze sono nel repo (ramo `scaling-49046-ops`) | non scritto |
| `results/scaling_49046_20261118` | 16,4 | 1 | checkpoint archiviati su `$WORK` | 7 GPU-ore prenotate, lettori fino a 400 core-ore; lettura scientifica non ancora firmata |
| `results/pilot_posa` | 14,1 | ottobre | `runs/pilot_posa` | 0,67 GPU-ore per estrazione |
| `results/scaling_300m_20261105` | 13,9 | 1 | **300M a 5.000, senza copia** | 4,85 GPU-ore + 38,8 core-ore |
| `results/pose_slots_20261102` | 8,2 | ottobre | `runs/pilot_posa` | 1,16 GPU-ore + 10,3 core-ore |
| `results/logsquare_evaluation_20261105` e `_20261107` | 7,6 | 3 | `runs/logsquare_20261105` | 1,74 GPU-ore + 13,1 core-ore |
| `results/tokenizer_pose_readout_20261103` | 2,5 | 3 | cache di `tokenizer_evaluation_20261103` | solo CPU |
| `results/tokenizer_probe_20261103` | 0,07 | 3 | come sopra; T100-G 19.618 è già su `$WORK` | 41,9 core-ore |
| `pilot_obiettivi_20261024` | 20,2 | ottobre | `runs/pilot_obiettivi` | non scritto |
| `readout_canale_20261023` | 10,1 | ottobre | `runs/w1arm` (deduzione) | 2,74 GPU-ore |
| `pilot_posa_20261026` | 9,7 | ottobre | `runs/pilot_posa` | circa 1,4 GPU-ore |
| `temponet_db8` | 9,0 | TEMPONet | grezzo DB8, `temponet_db8_cache.sbatch` | al più 8 core-ore |
| `temponet_emg2pose` | 6,3 | TEMPONet | tar di emg2pose, `emg2pose_eval_targets.sbatch` | 4,5 core-ore |
| `w1arm`, `w1cal`, `w1sel_1610` | 6,2 | ottobre | `runs/w1arm`, `runs/w1cal`, `runs/w1cat_1510` | non scritto |
| `anchor_candidates`, `p1_sanity_0410`, `p2_sanity_0410`, `step1_probe_sanity_0410_0810` | 1,7 | ottobre | checkpoint di `runs/sanity_0410` | 0,37 GPU-ore la prima; 0,92 GPU-ore P1 e P2 insieme; l'ultima non scritto |
| `emg2pose_reference` | 0,8 | ottobre | tar di emg2pose, `extract_emg2pose_reference.sbatch` | al più 3 h di CPU seriale |
| `step3` | 0,7 | ottobre | `gate_d8.sbatch` (gli esiti del gate sono nel repo) | non scritto |
| `emg2pose_mini` | 0,6 | ottobre | si riscarica dall'S3 pubblico di Meta (non è una cache) | scaricamento |

## H. Già copiato su `$WORK` (da rileggere alla riapertura)

- `results/consolidation_long_20261105`, 19,6 GiB: copia completa verificata con sha256 il 07/11 (354 file). Non riletta da allora.
- Checkpoint del 30M e del 300M: vedi B.
- `results/tokenizer_probe_20261103/19618/T100-G` (26 file) e i due file di `data/raw/neurorvq_checkpoint`.

## I. Da chiedere alla linea

- `wearusfm_runs/diag`, 30,2 GiB (linea 1): diagnostiche dall'08/11. Secondo i documenti sono copie del checkpoint (4,4 GB) e
  fixture sintetiche della diagnosi d'identità di P1 del 16/11 (fino a 32 GB), che si rifanno rilanciando la diagnostica; rapporti
  ed esiti sono nel repo. I 30,2 GiB misurati sono compatibili con quella descrizione, ma il contenuto file per file non è
  verificato: prima di considerarla sacrificabile serve la conferma della linea 1.
- `wearusfm_runs/q_sample` (1 MiB): cartella vuota il 12/11 e il 04/12, origine non trovata nei documenti. Nessuna perdita possibile.
- Le uscite nate dopo il 04/12 (per esempio `wearusfm_runs/contrastive_targets_long_20261203` della linea 3, che archivia da sé i
  checkpoint su `$WORK`): non ancora lette.

## Somme di controllo

Le somme sono fatte sui MiB di `du` del 04/12 e poi divise per 1.024; sommando le cifre già arrotondate l'ultima cifra può
cambiare di uno.

- Tutto: `data/raw` 1.119,7 + `data/processed` 363,9 + SEEDS 55,6 + `wearusfm_runs` 374,3 + `external` 0,004 = 1.913,6 GiB
  (1.959.513 MiB).
- `data/processed` + `wearusfm_runs` + SEEDS = 793,9 GiB (812.934 MiB).
- `wearusfm_runs` = `results` 160,1 + `runs` 118,4 + `diag` 30,2 + il resto 65,6 = 374,3 GiB.
- Sezione G: le righe sommano a 171,1 GiB. `results` = A 34,8 + le righe di G sotto `results/` 105,7 + `consolidation_long` 19,6 +
  `pose_temponet_diag` 0,04.
