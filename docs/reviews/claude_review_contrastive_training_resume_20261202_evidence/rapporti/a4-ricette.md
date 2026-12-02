# Revisore a4 · Le sei ricette (punto 3, prima metà)

Candidato `4bef3160`, base `d7f62939`. Script del revisore in
`/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume/agents/a4-ricette/`
(`check_recipes.py`, `check_candidate.py`, `diff_recipes.py`). Gli alberi estratti (sorgente congelato `e05c0582` e base) sono stati cancellati alla fine.
Il clone condiviso non è stato modificato (`git status --short` vuoto). Nessun comando di rete, di invio o di coda.

## Esito in breve

- Le sei ricette sono corrette. Con il sorgente congelato della coorte (`source_digest` = `40d39f56…`, estratto da `e05c0582`)
  `validate_recipe(..., "training", ...)` le accetta tutte e sei. Coincidono con `calibrated_configs(endpoint)`.
  `validate_cohort` le accetta tutte e sei tramite il ramo `split_expected`.
- Dal benchmark cambiano solo `max_steps` (576 → 5000 o 19618) e `schedule.keep_checkpoints` ([544, 5000, 19618] → [5000, 19618]). Sono 163 campi foglia per ricetta.
  Fra le sei ricette variano solo `contrastive.arm` e `max_steps`.
- **Rilievo importante.** Con il sorgente del candidato (`65b1e83e…`) il primo controllo che respinge non è il pin del sorgente della coorte.
  Respinge prima l'autenticazione della calibrazione, sia in `validate_recipe` sia in `validate_cohort`: `contrastive_source_compat` dice «current execution source inventory/pins differ».
  Il documento cita come ostacoli solo il rapporto fallito e la coorte con un altro sorgente.

## Rilievi

### R1 · importante · Con il sorgente del candidato anche la ricetta e la calibrazione non si autenticano
- Dove: `scripts/contrastive_prepare.py:288-292` (`calibration_report` → `validate_historical_evidence`), `scripts/contrastive_source_compat.py:161-162`,
  `scripts/contrastive_run.py:47` e `:59`. Documento: `docs/contrastive_training_resume_20261202.md`, sezione «Dal verdetto tecnico al confronto scientifico».
- Prova (ESEGUITA, `check_recipes.py` sul clone): `source_digest(candidate) = 65b1e83e…` e `cohort source_sha256 = 40d39f56…`.
  `validate_recipe FAIL C0.19618.config.json ValueError('historical evidence compatibility: current execution source inventory/pins differ')`.
  Lo stesso errore esce da `validate_cohort` non modificato (`check_candidate.py`).
  Il percorso è questo. Il `source_sha256` del rapporto di calibrazione (`40d39f…`) è diverso dal sorgente corrente. Allora si chiama il validatore di compatibilità.
  Quel validatore è legato a un'altra campagna (`contrastive_comparison_20261116`, `current_source_sha256` `46938f…`) e confronta l'intero inventario dei sorgenti, quindi fallisce.
- Prova (ESEGUITA): ho saltato la sola autenticazione in memoria (`check_candidate.py`). Così `validate_recipe` accetta le sei ricette.
  `validate_cohort` invece si ferma su `'cohort calibration/source pins differ'` (riga 63). Il pin del sorgente è quindi il secondo cancello, non il primo.
- Conseguenza: oggi anche `--recipe-only` del candidato rifiuta le sei ricette. Non è un errore di ricetta. Il futuro adattamento citato nel documento
  deve autenticare anche il rapporto e la cartella della calibrazione con il sorgente nuovo, non solo la coorte e i rapporti di preflight.
  Nessun test del candidato esercita `validate_recipe`/`validate_cohort` sulle evidenze vere con il sorgente nuovo.
- Correzione proposta: aggiungere al documento e al futuro adattamento l'autenticazione della calibrazione (`calibration_run` e `calibration_receipt`) sotto il sorgente nuovo.
  Aggiungere poi un test che faccia passare le sei ricette da `validate_recipe("training")` e `validate_cohort` con le evidenze archiviate.

### R2 · minore · Il rapporto del diagnostico citato dal piano non è nell'albero del candidato
- Dove: `training_proposal_20261202/plan.json`, `evidence.targeted_measurement`.
- Prova (ESEGUITA): il percorso `results/.../execution_20261127/run/report.json` non esiste nel clone (0 file `execution_20261127` in `git ls-tree 4bef3160`).
  `337f495f` non è antenato di `4bef3160` (`merge-base --is-ancestor` falso). Si trova su `origin/worktree-claude-training-engine`.
  Il byte-hash è corretto: `git show 337f495f:…/report.json | shasum` dà `9672c8ec…`, come il file nel worktree di Claude. Lo `status` è `SUPPORTED`.
- Correzione: dichiarare nel piano che il percorso si risolve nel commit `337f495f`, oppure portare la raccolta nel ramo prima della release.
  Il validatore futuro deve leggere il file da quel commit.

### R3 · nota · Il confine di produzione 5000→5001 è fuori dalla finestra densa delle diagnostiche, il fork provato 544→545 no
- Dove: ricette, `contrastive.grad_every=100`, `grad_steps=[256,512,1962,5000,19618]`, `grad_dense_start/end=513/576`. `ContrastiveConfig.wants_gradients` in
  `src/wearusfm/training/contrastive_objectives.py:107-111`, `pose_grad_every=500` in `run.py:1631`.
- LETTO e dedotto: al passo indice 5000 (aggiornamento 5001) `wants_gradients` è falso (5001 non è multiplo di 100, non è in `grad_steps`, non è in 513-576).
  Anche `grad_diag` della posa è falso (5001 % 500 ≠ 0). Al fork del diagnostico (545) invece la finestra densa era attiva: c'erano `autograd.grad` e `all_reduce` in più.
  Il backward preparatorio di produzione gira quindi in un regime più semplice di quello misurato. Non vedo un rischio di risultato. È una differenza di condizione che il documento non elenca.
  Il documento dice già che la prima applicazione su CUDA al 5.000 «rimane da osservare».
- Controllo proposto: nella ricevuta del 5.001 registrare anche che non c'erano diagnostiche di gradiente in quel passo.

### R4 · nota · Dipendenze da SCRATCH
- Dove: ricette, `loader.pose_root = /leonardo_scratch/large/userexternal/sbenatti/data/processed/emg2pose_pose`. `contrastive_run.py:330` deriva da lì `pose_stats.json`, che è uno dei quattro pin.
  Il job storico usa le radici `$WORK/data/processed` e `$SCRATCH/data/processed` (`releases/benchmark_20261121/benchmark_CN.job.json`).
- LETTO: `refresh_scratch.sbatch` copre `data/processed` (riga 22), quindi anche `emg2pose_pose`. Secondo il registro, il prossimo rinfresco va autorizzato per il 03/12.
  Senza rinfresco, i file rinfrescati il 12/11 scadono intorno al 22/12. I sette job (sei training e il checkout) chiedono 6 h 55 + 8 h 10 per braccio.
  Le uscite dei nuovi job vanno su SCRATCH per la decisione del 27/11, compresi i checkpoint a 5.000 da cui riparte la continuazione.
  Né il piano né il documento citano queste scadenze.
- Proposta: una riga nel piano che leghi i lanci al rinfresco del 03/12 e all'archiviazione con SHA dei checkpoint a 5.000 e 19.618 fuori da SCRATCH.

## Verifiche positive (ESEGUITE salvo dove indicato)

1. **Impronte delle ricette:** `shasum -a 256` delle sei ricette materializzate coincide con `plan.json.config_sha256` (6/6).
2. **Validatori di produzione con il sorgente congelato** (`git archive e05c0582 src scripts` + risultati necessari; `source_digest` = `40d39f568958…`, uguale al `source_sha256` della coorte e della calibrazione).
   Anche la base `d7f62939` ha `source_digest` = `40d39f56…`: il candidato è il primo cambio di sorgente.
   - `validate_recipe(raw, "training", calibration_report, calibration/)`: **OK 6/6**.
   - `raw == calibrated_configs(receipt, run_dir, max_steps)[arm]`: **True 6/6** (questo comprende l'autenticazione completa della calibrazione).
   - `validate_cohort(cohort.json, calibration_report, run_dir, ricetta)`: **OK 6/6** (ramo `split_expected`; `found` per uguaglianza esatta).
   - I tre membri della coorte coincidono con `calibrated_configs(576)` e con i loro pin di byte e SHA (3/3).
   - `contrastive_run.py` del candidato aggiunge solo la politica di ripresa e il nome del profilo numerico. `validate_recipe` e `validate_cohort` non cambiano. `contrastive_prepare.py` è identico a `e05c0582` (diff vuoto).
3. **Confronto con il benchmark** (`diff_recipes.py`, 163 campi foglia): per ognuna delle 6 ricette ci sono esattamente 2 differenze, `max_steps` e `schedule.keep_checkpoints`, come sopra. Fra le sei ricette cambiano solo `contrastive.arm` e `max_steps`.
4. **Pesi calibrati:** in tutte e sei le ricette `nce_weight = 0.11847082160202581` e `rnc_weight = 0.32885281420266826`. Sono uguali (==) a `calibration_report.json.weights`.
   Il rapporto ha `status PASSED_FOR_REVIEW` e `failure_reasons []`. Lo SHA del rapporto è `20cb9005…`, come nel piano e nella coorte.
5. **Contenuto scientifico** (letto dalla ricetta CN.19618, uguale nelle altre a parte braccio e dose):
   - `loader.rms_window_ms 100.0`, `loader.ms_fast_window_ms 125.0`, `target_version step1_psd_power_shape_energy_fast125_v3`;
   - `model.window_ms 100.0`, `patch_ms 25.0`, `tokenizer_activation gelu` scritti in modo esplicito; `tokenizer_logsquare false`, `spectral_branches []`, `rvq_codes null`;
   - `jepa.jepa_weight 0.0`, `masked_loss_radius 0` (esplicito, come T100-G con JEPA spenta), `anchor_weight 0.2`, `pose_weight 1.0`, `ema 0.996`;
   - `seed 0`, `batch_size 32`, `accum_steps 1`, `lr 1e-4`, `warmup_steps 1962`, `weight_decay 0.05`, `grad_clip 1.0`, `amp_bf16 true`, `prefetch true`, `muscle_dropout 0.4`;
   - `schedule {wsd, total_steps 49046, decay_fraction 0.2, keep_checkpoints [5000, 19618]}`: il decadimento comincia a 39.237, oltre 19.618. Il learning rate dipende solo dal passo (`_lr_at`), non da `max_steps` (letto: `run.py`);
   - `eval_every`, `ckpt_every`, `fixed_eval_every`, `pose_panel_every`, `pose_grad_every` = 500. A 5.000 la prima fase fa valutazione, valutazione fissa, pannello, checkpoint con nome e un ultimo `save()` (letto: `run.py:1783-1820` e `:1835`).
     Le prime quattro cose le fa anche un training continuo. Il `save()` finale riscrive lo stesso stato e non consuma RNG di training. `19618` non è multiplo di 500, ma `step == max_steps` forza la valutazione finale anche nel continuo;
   - `fill_steps 256`, `ramp_steps 256`, `grad_every 100`, `grad_steps [256,512,1962,5000,19618]`, finestra densa 513-576. Tutto coincide con `plan.json.common` della campagna (`b03c0bc6…`).
   - Ranghi 4 e worker 6 non stanno nella ricetta. Li fissano la release (`world_size`, `workers_per_rank`) e `num_workers=6` in `contrastive_run.py`.
6. **Che cosa distingue i bracci** (letto e poi eseguito):
   - `ContrastiveConfig.weights(step)` (`contrastive_objectives.py:102-105`) è l'unico punto che legge `arm`, a parte la validazione.
     `attach` calcola sempre InfoNCE e RnC. Imposta `pending` e aggiorna la coda allo stesso modo in tutti i bracci (commento a riga 260 e `commit`).
     La perdita è `sum(weight*num*ws/den)` (`jepa.py:275`), quindi un peso zero tiene il termine nel grafo con gradiente nullo.
     `find_unused_parameters` è falso (nessun `rvq_codes` né `keep_readout`).
   - ESEGUITO: con le tre ricette `WearUsFM(cfg.model)` + `attach_contrastive_head` danno **270 parametri addestrabili, 28.559.133 valori, 4 nel proiettore** in C0, CN e CR.
     `weights(step)` ai passi indice 0, 255, 256, 383, 511, 4999, 5000, 19617: C0 sempre (0,0); CN (0,0), (0,0), (4,63e-4, 0), (0,0592, 0), poi 0,11847 pieno; CR lo stesso schema su RnC fino a 0,32885.
     I pesi diventano pieni dall'aggiornamento 512 (indice 511).
   - Nota (letta): in C0 e in CR il proiettore riceve gradiente zero ma subisce comunque il weight decay di AdamW. Il teacher lo segue con l'EMA e la coda usa le sue chiavi. È lo stesso meccanismo previsto dalla campagna (`all_arms_compute_both_terms_and_memory`, `same_projection_all_arms`), non una differenza nuova.
7. **Pin del piano** (`shasum -a 256`):
   `results/infra/contrastive_targets_20261118/plan.json` = `b03c0bc6…` ✓;
   `cohort.json` = `2e611964…` ✓;
   `calibration_report.json` = `20cb9005…` ✓;
   `estimate.json` = `0880c156…` ✓;
   `preflight_readout.json.gz` decompresso = `d4300a2e…` ✓, con `status FAILED_REQUIRES_REVIEW` e motivo «CN: common-checkpoint historical bounds or invariants failed» ✓;
   rapporto del diagnostico a `337f495f` = `9672c8ec…` ✓, `SUPPORTED` ✓ (vedi R2);
   `scientific_readout d7f62939` contiene `docs/reviews/contrastive_cn_restart_science_20261202.md` ✓;
   `candidate_source_sha256`: `source_digest()` sul clone del candidato = `65b1e83eeaaf…` ✓.
8. **Ingressi:** le `input_sha256` della calibrazione coincidono con i pin del job storico CN e con `plan.json.input_sha256` della campagna (4/4: manifest, scales, window_seconds, pose_stats).
   `pose_root` è uguale nel benchmark e nelle sei ricette.

## Non verificato

- Nulla su CUDA e NCCL: il backward preparatorio a 5.001, la neutralità al confine, il costo del backward aggiuntivo e il comportamento di bf16.
- L'esistenza e le date attuali dei file su SCRATCH e WORK (niente ssh). I pin degli ingressi li ho verificati solo come stringhe contro le ricevute archiviate.
- Se all'avvio della continuazione qualche preparazione (valutazione, pannello, loader) consumi RNG in modo diverso dal continuo. Questo tocca il codice di ripresa ed è materia di altri revisori.
- I test del candidato non li ho rieseguiti: Claude ne ha già fatti passare 35. Il preventivo non è nella mia parte.
