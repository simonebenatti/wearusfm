# Controprova del rilievo R3 (a6-accettazione-critico)

Esito: regge solo in parte. Gravità corretta: **minore** (dichiarata: importante).

## Che cosa regge (LETTO)
- Protocollo `docs/contrastive_training_resume_20261202.md`, riga 35: descrive l'adattamento futuro per categorie ("coppia dei rapporti storici esatti, stesso fork, diff rivisto, pin di budget e decisione; rifiutare ulteriore fallimento, altro rapporto, altro sorgente, altra coorte"). Non elenca il predicato esatto dell'esito ammesso (solo exp_avg 266-269 del CN, CR PASSED, nessuna voce inconclusiva).
- `scripts/contrastive_source_compat.py` righe 16-24 e 155-163: il vecchio helper è legato a `HISTORICAL_SOURCE_SHA256 = ab2d6460…` e a cinque file cambiati; col candidato rifiuta ("current execution source inventory/pins differ"). Non l'ho rieseguito, ma il codice lo impone.
- `scripts/contrastive_benchmark_readout.py` riga 494: il motivo è generico ("common-checkpoint historical bounds or invariants failed"). Righe 529-540: `authenticate_preflight` vuole `PASSED_FOR_REVIEW` e ricalcola con `read_preflight`. Vero.
- Diff del candidato sotto `scripts` e `src`: esattamente `scripts/contrastive_run.py`, `src/wearusfm/training/run.py` e il nuovo `ddp_resume.py` (ESEGUITO: `git diff --stat d7f62939..4bef3160 -- scripts src`, 3 file, +125/-5).
- Nessun test nuovo prova la neutralità a politica spenta negli stadi calibrazione/benchmark. I tre file di test toccati riguardano training e pacchetto. Per lettura il percorso è neutro: `validate_release` vuole la politica `None` fuori dal training e passa `contrastive_resume_warmup=(a.stage == "training")`.

## Che cosa si confuta (ESEGUITO, lettura dei pin)
"Mancano i pin" è in gran parte falso. `training_proposal_20261202/plan.json` fissa già:
- `candidate_source_sha256 = 65b1e83e…`;
- `historical_preflight_uncompressed_sha256 = d4300a2e…`, con `historical_status = FAILED_REQUIRES_REVIEW`;
- `targeted_measurement.sha256 = 9672c8ec…`, `status = SUPPORTED`, commit `337f495f…`;
- la coorte storica `cohort.json` (sha `2e611964…`), che contiene `source_sha256 = 40d39f56…`: quindi 40d39f56 è fissato in modo transitivo;
- il piano del diagnostico (`cn_restart_probe_20261121/plan.json` righe 19 e 24) fissa il fork `aa5952f0…` e l'endpoint `bb39f339…`;
- il preventivo `estimate.json` (`0880c156…`).
Manca davvero solo il pin della firma di Simone, che non esiste ancora.

## Perché minore
- Il candidato non è eseguibile: `status = REVIEW_REQUIRED`, `training_approved = false`, `submit_jobs = false`. Il protocollo dice che una release vuole un adattamento nuovo, da rivedere prima del checkout.
- Il rischio residuo è solo nella specifica di quel futuro adattamento: il predicato esatto dell'esito ammesso e gli insiemi di file. Si chiude nella sua review. Oggi non cambia il risultato scientifico e non fa partire o sprecare job.

## Correzione proposta
Aggiungere al protocollo una riga con il predicato ammesso: unica voce CN; solo exp_avg 266-269 in continuo/A e continuo/B; CR PASSED; nessuna voce inconclusiva. Aggiungere gli insiemi esatti dei file cambiati e aggiunti. Nella release, un test di neutralità a politica spenta per calibrazione e benchmark.

## Non verificato
Non ho rieseguito `validate_cohort` né `authenticate_preflight`. Non ho verificato che il rapporto 9672c8ec citi davvero aa5952f0 e bb39f339 al suo interno; li ho trovati nel piano del diagnostico.
