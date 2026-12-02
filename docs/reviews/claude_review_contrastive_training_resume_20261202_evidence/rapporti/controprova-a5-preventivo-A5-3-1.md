# Controprova del rilievo A5-3 (walltime SLURM non legato ai tetti)

Esito: il rilievo REGGE. Gravità corretta: importante (confermata).

## Che cosa ho controllato (tutto LETTO nel clone al candidato 4bef3160, nessun comando di rete o di invio)

1. `git diff --stat d7f62939..4bef3160 -- scripts/contrastive_job.py scripts/slurm scripts/contrastive_release.py` (ESEGUITO): uscita vuota. Il candidato non tocca né il wrapper né gli sbatch.
2. `scripts/contrastive_job.py:14-17`: `GPU_MODES = {'cuda','calibration','full','resume'}`, `MODES = GPU_MODES | {'audit','readout'}`, `ALLOCATED_SECONDS` = 1800 per i modi GPU. Non esiste un modo di training. `build_command` (righe 62-68) rifiuta qualsiasi job senza `status == 'APPROVED_FOR_PREFLIGHT'` e senza una cella del preflight.
3. `scripts/slurm/`: gli unici sbatch contrastivi sono `contrastive_preflight_cpu.sbatch`, `contrastive_preflight_gpu.sbatch`, `diagnose_contrastive_common.sbatch`. Lo sbatch GPU ha `--qos=boost_qos_dbg` e `--time=00:30:00` fissi; legge `TimeLimit` con `scontrol` e lo passa a `contrastive_job.py --allocated-seconds`, che lo confronta solo con i 1800 s del preflight.
4. `scripts/contrastive_run.py:158-160` (`validate_measured_budget`): confronta `4 * release["time_limit_s"] / 3600` con il tetto di fase. `validate_release` (riga 188-190) richiede solo che `--time-limit-s` coincida con `release["time_limit_s"]`. Nessuna lettura del `TimeLimit` SLURM nel percorso di training.
5. `estimate.json`: `training_job.qos = "normal"`, `requested_wall_s` 10500/29400 (C0), 10200/29100 (CN), e i valori CR indicati dal rilievo. Il wrapper esistente non può allocarli (dbg, 30 minuti).

## Tentativi di confutazione, falliti

- Il limite del trainer (`run.py:1618`, `out_of_time` quando `time.time() - t_start > time_limit_s`) ferma il ciclo di training. Questo limita la spesa nel caso normale, ma non copre un blocco (per esempio NCCL appeso o caricamento iniziale): in quel caso conta solo il `--time` SLURM, che oggi nessun componente lega al tetto.
- Il documento `docs/contrastive_training_resume_20261202.md` dichiara che serve un «futuro adattamento» per la release e il piano ha `training_approved=false`, `submit_jobs=false`. Questo spiega l'assenza, ma conferma il fatto: oggi il legame non c'è.

## Perché importante e non bloccante

Il candidato non è una release eseguibile: con il wrapper attuale un job di training non può partire. Quindi non spreca job oggi. Ma la release dovrà aggiungere modo di training, sbatch con `--time` uguale al tetto di fase, qos normal e controllo dei secondi allocati, come il preflight. È una lacuna concreta da chiudere prima della release.

## Non verificato

Nulla su CUDA/NCCL o sul comportamento reale di SLURM. Non ho rieseguito il calcolo di arrotondamento del revisore.
