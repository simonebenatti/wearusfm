# Revisore a2: ingresso reale e due fasi del training (candidato 4bef3160)

Base d7f62939, candidato 4bef3160, clone in sola lettura (`git status --porcelain` vuoto alla fine: 0 righe).
Cartella di lavoro: `.../rev_resume/agents/a2-ingresso-e-fasi/` (script `exp.py`, `compare.py`, `resume_cases.py`,
`chain_check.py`, `recipe_check.py`; le cartelle grandi sono state cancellate, restano 2,4 MB).
Nessun comando di rete, nessun submitter, nessuna scrittura nel clone o nei worktree.

## Sintesi

Il percorso `main -> validate_recipe -> validate_release -> validate_resume -> numeric_profile -> train` è coerente
e si ferma in modo sicuro. A flag spento `train()` è identico alla base: lo mostrano il diff e un esperimento CPU con
35 checkpoint uguali byte per byte. La continuazione riconosce bene il proprio braccio: 13 controesempi su 16 sono
rifiutati. Passano solo una coppia summary/checkpoint di due run con la stessa identità e due varianti del config.
Train ne blocca una dopo.

Quattro rilievi importanti:
- con il sorgente candidato, `validate_recipe` per lo stage training fallisce già sulla riga 311 di `main`, anche con
  `--recipe-only`, e su tutte e sei le ricette. Il protocollo non lo dice. Di conseguenza l'adattamento annunciato
  deve coprire anche la ricevuta di calibrazione e l'audit;
- il costruttore dei job (`contrastive_job.py`) non ha una modalità training;
- l'archiviazione della prima fase non è un controllo meccanico;
- per una continuazione interrotta non è descritto alcun recupero.

## 1. Riconoscimento del checkpoint del proprio braccio (validate_resume)

LETTO: `scripts/contrastive_run.py` righe 227-257. Campi legati:
- release: sha256 di `checkpoint.pt` e di `summary.json` (r. 230-232);
- summary: `steps == 5000`, `stopped == max_steps`, `contrastive.initial_sha256` della coorte, provenienza
  `calibration_sha256`, `contrastive.config.arm` della release, STOP assente (r. 236-240);
- checkpoint: `step == 5000`, `world_size == 4`, `contrastive_initial_sha256`, provenienza uguale a quella del
  summary, `queue.last_step == 4999`, 4 `rank_rng` (r. 242-247);
- solo per il training: marcatore nella release e nel checkpoint, `contrastive_resume_warmup` del summary uguale a
  `{policy, checkpoint_step: None, applied_before_update: None}`, `world_size` del summary uguale a 4, braccio nel
  config del checkpoint e nello stato contrastivo, provenienza uguale a quella attesa dalla release (sorgente, coorte,
  calibrazione, ingressi) (r. 248-257).

ESEGUITO: `resume_cases.py`, 17 casi con checkpoint e summary veri su disco, release con i pin ricalcolati.
```
baseline                         ACCEPTED
other_arm                        REFUSED: resume requires the successful matching 5000-update split
other_cohort                     REFUSED: training continuation requires its own matched first phase ...
other_cohort_initial             REFUSED: resume requires the successful matching 5000-update split
no_marker_benchmark              REFUSED: training continuation requires its own matched first phase ...
marker_ckpt_summary_legacy       REFUSED: training continuation ...
summary_already_resumed          REFUSED: training continuation ...
ckpt_step_5500                   REFUSED: resume checkpoint state disagrees with the successful four-rank split
summary_step_4500                REFUSED: resume requires the successful matching 5000-update split
time_limit_stop                  REFUSED: resume requires ...
stop_file                        REFUSED: resume requires ...
world_size_2                     REFUSED: resume checkpoint state disagrees ...
other_source                     REFUSED: training continuation ...
release_policy_missing           REFUSED: training continuation ...
different_student_same_identity  ACCEPTED
config_lambda_changed            ACCEPTED
ckpt_config_maxsteps_576         ACCEPTED
```
Commento:
- `different_student_same_identity`: summary e checkpoint di due run diversi con la stessa identità passano.
  validate_resume non lega `summary.contrastive.final_student_sha256` (o il teacher) ai pesi del checkpoint.
  Il rischio pratico è basso, perché il rilascio fissa gli sha dei due file nella stessa cartella. Proposta: confrontare
  `state_sha256(state["student"])` con `final_student_sha256`.
- `config_lambda_changed`: validate_resume controlla solo il braccio del config. Il resto lo blocca
  `train._check_resume_recipe` (LETTO run.py r. 840-845), ma solo dopo `init_process_group` e dopo l'apertura
  esclusiva di `numeric_profile.resume19618.rank*.json`. Così la cartella resta sporca.
- `ckpt_config_maxsteps_576`: `max_steps` è un campo operativo (RESUME_OPERATIONAL, r. 836). Train lo accetta.
  In pratica però un summary con steps 5000/max_steps viene solo da un run con max_steps 5000. Per le ricette di
  benchmark c'è anche il controllo dello schedule (keep_checkpoints diversi, r. 1330).

## 2. Politica registrata all'avvio

LETTO (diff di run.py):
- il marcatore `ddp_resume_policy` entra in **ogni** checkpoint dei run con il flag (payload, r. 1492-1493), quindi
  anche nella fase iniziale. Il summary riceve `contrastive_resume_warmup` (r. 1853-1855);
- controllo in train (r. 1323-1326): `resume_state.get("ddp_resume_policy") != (POLICY if flag else None)`
  -> ValueError, subito dopo `torch.load` e prima di ogni altro controllo della ripresa;
- `contrastive_run` accende il flag per `stage == "training"`, in entrambe le fasi (r. 388).
ESEGUITO (`exp.py cross`, codice del candidato):
- checkpoint storico senza marcatore + flag acceso, 2 rank Gloo: entrambi i rank
  `REFUSED: DDP resume policy differs from the original training checkpoint`;
- checkpoint con marcatore + flag spento, 1 processo: `REFUSED` con lo stesso messaggio. Il checkpoint resta uguale
  byte per byte e nella cartella non compaiono altri file;
- flag acceso senza DDP: `REFUSED: the neutral resume backward requires distributed contrastive training`.
Dopo la ripresa, `main` controlla solo `steps` e `stopped` (r. 389-390). Nessuno verifica che il summary della
continuazione dica `checkpoint_step 5000, applied_before_update 5001` (minore).

## 3. Nomi delle ricevute e ripetizione dopo un'interruzione

LETTO: `numeric_profile_path` (r. 260-263) restituisce `numeric_profile.rank{r}.json` per la fase iniziale e
`numeric_profile.resume19618.rank{r}.json` per la continuazione, aperti con "x" (r. 378). Le ricevute del passaggio
preparatorio si chiamano `ddp_resume_warmup.step0005001.rank{r}.json`, anche loro "x" (ddp_resume.py).
Casi dedotti dal codice:
- (a) interruzione dopo il primo salvataggio (passo 5500, `ckpt_every` 500) o arresto per `time_limit`: `checkpoint.pt`
  cambia e il pin della release non torna più. Anche con un pin nuovo, il summary resta a 5000 mentre il checkpoint è
  a 5500, quindi il rifiuto è sicuro (casi ckpt_step_5500, summary_step_4500, time_limit_stop sopra);
- (b) interruzione prima di 5500 (summary e checkpoint ancora a 5000): validate_resume passa, poi l'apertura "x" del
  profilo `resume19618` dà FileExistsError su ogni rank prima di train. Non viene scritto alcuno STOP;
- (c) se qualcuno cancellasse a mano i profili, le ricevute `ddp_resume_warmup` già scritte farebbero fallire il
  passaggio preparatorio. Il ramo `numerical_failure` scrive allora STOP nella cartella (run.py r. 1647-1650 e 1829-1830).
In tutti e tre i casi si fallisce in modo chiuso, come vuole la regola «nessun retry cieco». Il protocollo però non lo
dichiara e non dice come si recupera. L'unica via è una release nuova con una cartella nuova, ricostruita dal
`checkpoint_step0005000.pt` e da un summary archiviato. Il costo è un'intera fase 5.001-19.618 ripetuta. Vale lo stesso
per una fase iniziale interrotta: senza summary a 5000 c'è solo un run nuovo da zero.

## 4. Chiamanti e comportamento a flag spento

ESEGUITO: `grep` su src, scripts e tests. `train(` è chiamata da scripts/branch_pilot.py,
contrastive_cuda_check.py (2), contrastive_run.py, diagnostics/contrastive_common_checkpoint.py, step1_ab.py, step2c.py,
train_jepa.py, src/wearusfm/harness/finetuning.py e da 30 file di test. `contrastive_resume_warmup` compare solo in
contrastive_run.py (2), run.py (7), test_contrastive_run.py (2) e test_contrastive_training_warmup.py (5).
`validate_release` è chiamata da contrastive_run.main, test_contrastive_run.py e
releases/calibration_20261120/check_local.py. `scripts/logsquare_train.py` ne ha una omonima, ma è un'altra funzione.
`validate_resume` è chiamata da contrastive_run.main, contrastive_split_benchmark.py:115 (stage benchmark, quindi il
nuovo blocco training non si attiva) e dai test.
Parti del diff di run.py NON condizionate dal flag (LETTO):
- l'import di `ddp_resume.POLICY` dentro train, a ogni chiamata (r. 1324);
- il confronto del marcatore (r. 1325). Con il flag spento esige l'assenza della chiave: un checkpoint storico non ce
  l'ha, quindi non cambia nulla;
- `restart_step` e `warmed_update` (r. 1615-1616), mai usati se il flag è spento;
- `grad_diag` calcolato prima: stessa espressione di prima.
In validate_release il nuovo vincolo (r. 172-173) esige `ddp_resume_policy` assente fuori dal training. Le release
storiche non hanno la chiave (LETTO le chiavi di benchmark_CN.release.json).
ESEGUITO, esperimento di equivalenza: `exp.py equiv` con src della base e del candidato estratti con `git archive`,
stessi dati sintetici `_pose_setup`. Run eseguiti: CN e C0 a un processo; posa non contrastiva; CN e CR con 2 rank
Gloo. Ognuno ha fatto un run completo e una ripresa dal passo intermedio. Risultato di `compare.py`:
`file lists equal: True 79`, `byte-identical: 59`, 20 uguali a meno dei campi di tempo, `DIFFERENT: []`.
Tutti i 35 `.pt` sono uguali byte per byte; le differenze nei metrics sono solo `t_step_s`, `t_data_s` e `t_data_s_mean`.
ESEGUITO, regressione: 7 file di test (test_contrastive_run, historical_callsites, mmap_compatibility, resume_recipe,
stream_resume, contrastive_target_resume, contrastive_job): **98 passed** in 110,85 s.

## 5. validate_release e che cosa oggi blocca un training

Ordine in `main` per lo stage training:
1. `validate_recipe` (r. 311), poi `calibrated_configs`, poi `authenticate_calibration`;
2. dentro `validate_release` (r. 166-224): status/stage, `ddp_resume_policy`, source/config, world/workers, ingressi,
   review, tempo, audit (`validate_audit`, poi `validate_historical_evidence("audit")` se il sorgente differisce),
   accounting, calibrazione, coorte (`validate_cohort`, poi di nuovo `authenticate_calibration` e il confronto del
   sorgente della coorte), fase, `validate_measured_budget` (`authenticate_preflight`, poi la richiesta di
   PASSED_FOR_REVIEW);
3. `validate_resume` per la continuazione.
ESEGUITO con il codice del candidato (`recipe_check.py`, `chain_check.py`): `source_digest = 65b1e83e...`, uguale a
`candidate_source_sha256` del plan. La ricevuta di calibrazione ha il sorgente `40d39f56...`, cioè quello della base.
- `validate_recipe(stage training)`: **FAIL su tutte e 6 le ricette**, con «historical evidence compatibility:
  current execution source inventory/pins differ»;
- controllo eseguito sulla base d7f62939 (albero estratto): **PASS su tutte e 6**;
- `authenticate_calibration`: FAIL, stesso messaggio. `validate_cohort` per le 6 ricette: FAIL, stesso messaggio
  (prima ancora del confronto `cohort source_sha256 != source_digest`, r. 63-64);
- `validate_historical_evidence("audit")` sull'audit decompresso: FAIL, stesso messaggio;
- `authenticate_preflight` e `validate_measured_budget` sul preflight decompresso (sha d4300a2e..., uguale al pin del
  plan): FAIL con «preflight receipt did not pass every frozen gate» (status FAILED_REQUIRES_REVIEW).
Quindi con il candidato così com'è il primo controllo a respingere è `validate_recipe`, prima ancora di leggere la
release, anche con `--recipe-only` e `--validate-only`. L'adattamento futuro deve autenticare la ricevuta di
calibrazione e l'audit sotto il nuovo sorgente: oggi `contrastive_source_compat` ammette una sola transizione, quella
del 18/11. Deve poi coprire coorte e preflight. Il protocollo parla di «coorte con sorgente diverso» e «rapporto
storico fallito», ma non nomina calibrazione e audit, né il fatto che il controllo delle ricette dall'ingresso oggi fallisce.
LETTO: `scripts/contrastive_job.py` r. 129-161 costruisce solo comandi `calibration` o `benchmark`, con stage fisso
'benchmark', `--time-limit-s 1770` e senza `--measured-budget` o `--benchmark-summary`. Non esiste un percorso di job
per il training (nemmeno nel diff).

## 6. Che cosa resta della prima fase nella stessa cartella

LETTO:
- run.py r. 1503: `config.json` viene riscritto a ogni avvio (max_steps passa da 5000 a 19618);
- r. 1888: `summary.json` viene sovrascritto;
- r. 1556-1558: `metrics.jsonl`, `fixed_eval.jsonl` e `pose_panel.jsonl` vanno in append;
- r. 1813-1817: `checkpoint_step0005000.pt` è una copia di `checkpoint.pt` fatta al passo 5000. La continuazione non
  la riscrive;
- `numeric_profile.rank*.json` resta grazie al nome distinto.
ESEGUITO: in tutti e 10 i run CPU il `checkpoint.pt` finale, riscritto da `save()` dopo il ciclo, è uguale byte per
byte alla copia fatta nel ciclo allo stesso passo. È plausibile quindi che `checkpoint_step0005000.pt` coincida con il
`checkpoint.pt` fissato nella release. Non è verificato su CUDA con prefetch e 6 worker.
Per la lettura della posa a 5.000 bastano `checkpoint_step0005000.pt` (teacher) e il pannello a 5000 in
`pose_panel.jsonl`. Si perde invece il summary della prima fase: hash finali, copertura, tempi e memoria per il
consuntivo, `contrastive_resume_warmup`. Si perde anche il `config.json` a 5000. Archiviare il summary è quindi
necessario. Il checkpoint va archiviato, o almeno va verificato lo sha di `checkpoint_step0005000.pt` contro il pin,
perché serve per un eventuale recupero (punto 3). Nel candidato nessun controllo esige l'archiviazione prima della continuazione.

## Non verificato
- Esecuzione su CUDA/NCCL, bf16, prefetch con 6 worker, quattro A100. In particolare l'uguaglianza fra
  `checkpoint_step0005000.pt` e `checkpoint.pt` finale e il passaggio preparatorio al 5.001.
- `main()` per intero, che richiede quattro rank CUDA. I controlli sono stati eseguiti funzione per funzione.
- `validate_review_binding`, `validate_input_bindings`, `validate_audit_accounting` con una release di training vera
  (non ne esiste una).
- Il diagnostico del 27/11 e il preventivo (fuori dalla mia parte).
