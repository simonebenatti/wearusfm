# Controprova del rilievo R3 (a6-accettazione-critico)

Verdetto: il fatto regge, ma la gravità «importante» è eccessiva. Gravità corretta: **minore**.

## Che cosa è vero (LETTO)
- Il protocollo (`docs/contrastive_training_resume_20261202.md`, paragrafo «Dal verdetto tecnico al confronto scientifico», riga 35 circa)
  descrive l'adattamento futuro in prosa. Non elenca il digest storico `40d39f56`, il fork `aa5952f0`, l'endpoint `bb39f339` né il commit della firma.

## Perché non è «importante» (LETTO)
1. Il candidato non è eseguibile. `plan.json` ha `status=REVIEW_REQUIRED`, `training_approved=false`, `submit_jobs=false`.
   Il protocollo e `docs/decisioni.md` (riga 8433) dicono che rilascio del budget, pubblicazione dell'adattamento e lanci sono fasi successive.
2. Il sistema oggi si blocca da solo. Lo mostra la prova ESEGUITA dal revisore stesso: `validate_cohort` rifiuta il nuovo sorgente
   e `authenticate_preflight` rifiuta il rapporto FAILED. Nessun job può partire con un vincolo «troppo largo», perché il vincolo non esiste ancora.
3. Buona parte dei pin chiesti c'è già in `plan.json` (LETTO): `historical_preflight_uncompressed_sha256 = d4300a2e…`,
   `targeted_measurement.sha256 = 9672c8ec…` con `status = SUPPORTED`, `candidate_source_sha256 = 65b1e83e…`,
   `training_budget.sha256 = 0880c156…`, coorte `2e611964…`, calibrazione `20cb9005…`, le sei impronte delle ricette.
   Mancano solo `40d39f56`, fork, endpoint e firma: dati che l'adattamento dovrà fissare nel proprio codice.
4. L'adattamento è codice nuovo che entra nella release. Per le regole del progetto passerà da una review prima del deploy.
   Lì l'elenco di R3 è una buona lista di controllo. Chiederla ora nel protocollo non cambia risultato scientifico, costo o rischio dei training.
5. Punto 5 (test del diff neutro a politica spenta): per lettura il diff è neutro.
   In `run.py` con `contrastive_resume_warmup=False`: `grad_diag` è la stessa espressione spostata; il controllo della politica
   confronta con `None` e i checkpoint storici non hanno la chiave; nessuna chiave nuova nel checkpoint o nel summary.
   In `contrastive_run.py` riga 172 la release di calibrazione e benchmark deve avere politica `None`, altrimenti è rifiutata;
   `contrastive_resume_warmup` vale True solo per `stage == "training"`. Un test esplicito sarebbe utile, ma è una mancanza minore.

## Verifiche fatte
- ESEGUITO: estrazione dei campi di `plan.json` (pin elencati sopra); `git diff d7f62939..4bef3160 --stat` (13 file, 793+/14-);
  diff completo di `run.py` e `contrastive_run.py`; grep dei test sulla politica (solo stadio training coperto).
- Non verificato: il ricalcolo dei digest di inventario (preso dal revisore), nulla su CUDA/NCCL.

## Proposta
Tenere l'elenco di R3 come lista di controllo vincolante per la review dell'adattamento. Facoltativo ora: una frase nel protocollo
che rimandi a quei pin, e un test CPU che mostri `ddp_resume_policy=None` negli stadi calibrazione e benchmark.
