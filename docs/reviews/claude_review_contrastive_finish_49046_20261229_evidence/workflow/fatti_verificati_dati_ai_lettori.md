# Fatti già verificati dal revisore principale (29/12/2026, fra le 16:53 e le 17:05 CET)

Non vanno riverificati: servono come dati di partenza. Se un punto del codice li contraddice, segnalalo.

## Candidato
- Candidato: commit 79077c9f1a49cde5be995b886c30a81e4c5b17fb, un solo commit sopra 4ef65e40bed8e9edf4e8c453d82892a9fae5e28a (candidato del recupero C0, già rivisto, deployato come a18fe524 e usato dal job 474339).
- File cambiati (24): vedi file_cambiati.txt. Nessun file sotto src/ cambia. Cambiano tre script esistenti (contrastive_c0_inputs.py, contrastive_c0_monitor.py, contrastive_extension_jobs.py), un test esistente, e nascono finish_49046.py, finish_review.py, finish_submit.py, finish_49046.sbatch, cinque file di test, due documenti e l'area results/.../finish_49046_20261229.
- I cinque comandi chiesti da GPT, rieseguiti dal clone pulito: bash -n uscita 0; pytest 388 passed in 85,86 s, uscita 0; matrix uscita 0; describe uscita 0 (uscite in uscite/). Il ledger comune non cambia durante i test.

## Ledger comune sul Mac (~/wearusfm_local/jobs), letto alle 16:55
- Nessuna voce CONTRAST-FIN-*.
- Voci storiche presenti: CONTRAST-49K-C0-39237-20261216 (job 110748, agente claude, sha a63d9e27…, stato sottomesso), CONTRAST-49K-checkout-20261216, CONTRAST-LONG-{C0,CN,CR}-{5000,19618}-20261203, CONTRAST-LONG-checkout-20261203, CONTRAST-REC-C0-39237-20261226, CONTRAST-REC-checkout-20261226.
- NON esistono CONTRAST-49K-{C0-49046,CN-39237,CR-39237,CN-49046,CR-49046}-20261216.
- CONTRAST-REC-C0-39237-20261226/state.json: id uguale, campagna contrastive-c0-recovery-20261226, agente gpt, codice_sha a18fe524e3d2d3c41497c6055db9ae61dbd884b5, job_slurm 474339 (intero JSON, non stringa), stato "sottomesso".
- CONTRAST-LONG-CN-19618-20261203: job_slurm 21714; CONTRAST-LONG-CR-19618-20261203: 21716; CONTRAST-LONG-C0-19618-20261203: 67014911; tutti stato "sottomesso".

## Leonardo, in sola lettura, alle 17:02 (uscita completa: leonardo/letture12_genitori_percorsi_coda_20261229.out.txt)
- sacct -n -X -P -j 474339,21714,21716,67014911 -o JobIDRaw,JobName,State,ExitCode restituisce quattro righe, una per ID:
  67014911|CONTRAST-LONG-C0-19618-20261203|COMPLETED|0:0
  21714|CONTRAST-LONG-CN-19618-20261203|COMPLETED|0:0
  21716|CONTRAST-LONG-CR-19618-20261203|COMPLETED|0:0
  474339|CONTRAST-REC-C0-39237-20261226|COMPLETED|0:0
- Liberi (non esistono): $WORK/wearusfm_campaigns/contrastive-finish-20261229, $SCRATCH/wearusfm_runs/contrastive-finish-20261229, $WORK/wearusfm_runs/archive/contrastive-finish-20261229. Nessun ref deploy/contrastive-finish-* sul repo di Leonardo. Nessun log CONTRAST-FIN.
- Le sei impronte di ciascun genitore a 19.618 su WORK (phase_receipt, checkpoint.pt, summary.json, release.json, metrics.jsonl, config.json) sono uguali ai parent_pins del blocco prodotto da describe, per C0, CN e CR (18 su 18).
- Recupero a 39.237 su WORK: phase_receipt.json 8cf9618f…, checkpoint.pt = checkpoint_predecay.pt = 90d1237b…, first_update.json 8ea90faf… (uguale a parents/C0-19619.json del candidato), metrics.jsonl 4df15fd3…; la ricevuta su SCRATCH è uguale byte per byte a quella su WORK.
- L'archivio del recupero ha 40 file (39 + la ricevuta): allocation.json, C0.39237.config.json, checkpoint.pt, checkpoint_predecay.pt, config.json, ddp_layout.step0005000|0005001|0019619|0039237.rank0-3.json, ddp_resume_warmup.step0005001|0019619.rank0-3.json, first_update.json, input_check.json, metrics.jsonl, numeric_profile.resume39237.rank0-3.json, phase_receipt.json, progress.json, release.json, summary.json. Nella cartella di controllo su SCRATCH c'è anche progress.jsonl, che non va in archivio.
- input_check.json del recupero: sessions 18972, pose_sessions 17074, arrays 53120, metadata_and_header_inventory_sha256 3786138ba483e1c52a36f213aeff7f69b454c61a6b50e434d69d41d4520f561f, workers 8, scan_s 249,40, preparation_s 266; altre chiavi: sessions_by_dataset (17 voci), inputs_sha256 (4 voci), sampling (4 voci), elapsed_s.
- Ricevuta del recupero, observations: chiavi O-A, O-C, arm, coverage, endpoint, metrics, profiles, status. O-A = {"buckets": 7, "historical_layout": "not_recorded", "layout_sha256": "2fa998ef…", "parameters": 270, "ranks": 4, "status": "PASSED", "updates": [5000, 5001, 19619, 39237]}.
- first_update.json del recupero: chiavi O-A, O-C, arm, cell, deployment_commit, endpoint, prefix_sha256, profiles, slurm_job_id, status, update. O-A uguale a quella sopra ma con "updates": [5000, 5001, 19619]. O-C: ddp_resume_warmup.step0019619.rank0-3.json. profiles: numeric_profile.resume39237.rank0-3.json. update 19619, endpoint 39237, prefix_sha256 70b6b4a1… (= metrics.jsonl del genitore a 19.618), slurm_job_id "474339".
- O-A dei genitori a 19.618: C0 {"historical_layout": "not_recorded", "updates": [5000, 5001], resto uguale}; CN e CR {"historical_layout": "matched", "updates": [5000, 5001], resto uguale}. Le ricevute a 19.618 elencano 26 file.
- Coda dell'utente: solo DELTA-train-resume-20261217 (513183), PENDING per priorità dal 28/12 10:39:58, 4 GPU, limite 13:45:00.
- WORK: 1.006.823.448 kB usati su 1.073.741.824 (liberi 66.918.376 kB = 63,82 GiB), quota condivisa da 11 utenti.
- Scheduler: KillWait 180 s, OverTimeLimit 3 min. Partizione boost_usr_prod: limite 1 giorno. Reservation s_res_cmcc dal 01/01/2027 00:00 al 07/01/2027 00:00 (nodi non ancora letti).
- Il conto IscrB_WearUsFM finisce il 07/01/2027.

## Tempi osservati nel recupero 474339 (stesso tipo di job, 19.619 aggiornamenti)
- In coda 23 h 32 min 58 s; durata 20.512 s; scansione degli ingressi 249 s; preparazione complessiva 266 s; il dry run del runner sul nodo e la verifica del genitore stanno dentro i 266 s.
- La riga 2 del log del job era un JSON su una riga con recipe_valid true, release_valid true, source_sha256 3227df87…, config_sha256 3509edd2… (le chiavi esatte di quel JSON non sono state rilette oggi: vanno ricavate dal codice del runner).
