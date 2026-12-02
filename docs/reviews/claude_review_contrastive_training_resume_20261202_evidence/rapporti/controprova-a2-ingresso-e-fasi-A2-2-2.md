# Controprova del rilievo A2-2 (costruttore di job per lo stage training)

Esito: il fatto regge, la gravità «importante» no. Gravità corretta: **nota**.

## Il fatto è vero (LETTO)
- `scripts/contrastive_job.py` r. 129-159: per le modalità che non sono audit/cuda lo stage è `calibration` o `benchmark`, `expected_time = 1770`, comando con `--time-limit-s 1770`. Nessuna fase initial/resume del training.
- `git diff d7f62939..4bef3160 --stat` (ESEGUITO): 13 file, `scripts/contrastive_job.py` non compare.
- `scripts/contrastive_run.py` invece accetta già `--stage training` (r. 32, 46, 169, 172, 218, 291, 388).

## Perché non è importante
1. **Il candidato non è una release.** `docs/contrastive_training_resume_20261202.md` r. 33 e 35 (LETTO): il piano ha `training_approved=false`; «Per una release eseguibile occorrono il verdetto di Claude su questo diff, la decisione di spesa di Simone e un vincolo verificabile...»; «Il futuro adattamento deve autenticare...»; «Il checkout e i lanci competono alla chat Claude ... dopo la release». Il collegamento al launcher fa parte di quel passo successivo, che avrà la sua review.
2. **Nessun rischio di job sbagliato o sprecato in silenzio.** Con il costruttore attuale una release di training viene respinta prima di `execv` (r. 134-140): `status` dovrebbe essere `APPROVED_FOR_PREPARATION` ma una release di training è `APPROVED_FOR_TRAINING` (contrastive_run.py r. 169), `stage` sarebbe `benchmark` contro `training`, `time_limit_s` 1770 contro i tetti di fase (2 h 50 e oltre). Inoltre `validate_allocation` e la costruzione del comando avvengono prima del training. Al peggio il job si ferma in pochi secondi, senza toccare risultati o checkpoint.
3. **Non cambia il risultato scientifico né il preventivo.** Il preventivo (85,26 / 131 / 133,4 GPU-ore) dipende dai tetti di fase, non dal costruttore.

## Resta utile
Una riga nella checklist della release: costruttore (o launcher dichiarato) con stage training, tempo della release, budget, summary dei benchmark e stessa cartella per la continuazione, rivisto insieme alla release.

## Non verificato
Nessuna esecuzione del costruttore con una release di training (non esiste ancora una release di training da dare in ingresso).
