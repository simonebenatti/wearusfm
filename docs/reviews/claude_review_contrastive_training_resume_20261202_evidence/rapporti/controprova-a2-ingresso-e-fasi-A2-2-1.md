# Controprova del rilievo A2-2: manca un costruttore di job per lo stage training

Esito: il rilievo REGGE. Gravità corretta: importante, non bloccante.

## Che cosa ho verificato (LETTO, con grep e sed sul clone in sola lettura, HEAD 4bef3160)
- scripts/contrastive_job.py r. 1: la docstring dice «Execute one reviewed preflight cell». Il file serve solo il preflight.
- r. 14-17: `GPU_MODES = {'cuda','calibration','full','resume'}`. `MODES` aggiunge solo audit e readout. Non c'e' una modalità training. `ALLOCATED_SECONDS` vale 1800 per ogni modalità GPU.
- r. 129-161: `stage = 'calibration' if mode == 'calibration' else 'benchmark'`; `expected_time = 1770`; status richiesto `APPROVED_FOR_PREPARATION`; il comando finale passa `--stage` (calibration o benchmark) e `--time-limit-s 1770`. Non passa `--measured-budget` né `--benchmark-summary`. Il fatto affermato dal rilievo è vero.
- `git diff --stat d7f62939..4bef3160` (ESEGUITO): 13 file, nessuno è scripts/contrastive_job.py. Il candidato non tocca il costruttore.
- In scripts/slurm ci sono solo contrastive_preflight_cpu.sbatch, contrastive_preflight_gpu.sbatch e diagnose_contrastive_common.sbatch: nessun launcher di training.
- Invece scripts/contrastive_run.py accetta `--stage training` (r. 291), `--measured-budget` (r. 300), `--benchmark-summary` (r. 301) e richiede `APPROVED_FOR_TRAINING` e `ddp_resume_policy` (r. 169-173, 218-257). L'ingresso di campagna sa fare il training; manca chi lo invoca con i pin.

## Perché non è bloccante
- plan.json: `status REVIEW_REQUIRED`, `training_approved false`, `submit_jobs false`.
- docs/contrastive_training_resume_20261202.md, ultima sezione: «Per una release eseguibile occorrono ... un vincolo verificabile» e «Il futuro adattamento deve autenticare ...». Il candidato si dichiara non eseguibile e rimanda la release.
- Quindi la mancanza non fa fallire né sprecare job oggi: nessun job può partire da questo candidato.

## Limite della dichiarazione di GPT
- Il documento parla dell'adattamento del validatore, non nomina il costruttore di job né il launcher sbatch dei training (walltime 2 h 50 - 8 h 10, contro 1800 s fissi). La lacuna è reale e conviene chiuderla nel pacchetto di release: modalità training (o launcher dichiarato) con time limit della release, budget misurato, summary dei tre benchmark e stessa cartella fra fase iniziale e continuazione. Va rivista con la release.

## Non verificato
- Nulla eseguito su CUDA/NCCL; nessun test lanciato (non serviva per questo fatto).
