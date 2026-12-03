# Rapporto a1 - cancello delle evidenze (release d58b12f0)

## Q1 check_explained_finding (FATTO)
- Suite tests/cpu/test_contrastive_long_evidence.py: 40 passed in 5.97s.
- File veri (preflight_readout.json.gz e cn_restart_report.json.gz, pin gzip+contenuto): ACCETTATO; status storico resta FAILED_REQUIRES_REVIEW.
- Sui file veri i tensori >1% sono esattamente optimizer.state.266..269.exp_avg in CN continuous__reload_a e continuous__reload_b (0.01222, 0.01034, 0.01316, 0.01108); massimo degli altri 0.00919; CR max 0.00604; A/B identiche (0.0).
- 37 mutazioni in memoria (script mut1.py, output mut1.out): tutte rifiutate con ValueError (quinto tensore, uno dei quattro sotto 1%, exp_avg_sq, indice 265, sostituzione 269->265, CR non passato/tensore CR >1%, inconclusive, repliche A/B 1e-15, studente/teacher fuori soglia o NaN, diagnostico non SUPPORTED/altro fork/altro rapporto/update 546/ordinary diverso, ecc.).
- Osservazione: l'endpoint warm del diagnostico (actual 868565dd...) NON coincide col riferimento storico warm (4743abaf...); il cancello si affida al flag exact_scientific_payload=True del diagnostico (byte pinnato). Coerente con "scientific payload" (metadati/rng diversi), non un difetto.

## Q2 diagnostico (FATTO)
- `git show 337f495f:results/infra/contrastive_targets_20261118/cn_restart_probe_20261121/execution_20261127/run/report.json | shasum -a 256` = 9672c8ec...795ccb; `gzip -dc cn_restart_report.json.gz | shasum` = 9672c8ec...795ccb: IDENTICI. gzip = f2bff898... = DIAGNOSTIC_GZIP_SHA.
- preflight_readout.json.gz: gzip 497fc3ba..., decompresso d4300a2e... = READOUT_SHA; ultima modifica f23b7cca, antenato della base 6aa43199 (non toccato dal diff di release).
- decisions.json: pin del registro (40ae6e3d:docs/claude_GPT_shared, 1278708 B, b089a6fc...) e della review (7393463b, 29204 B, d456e418...) verificati con git show; riga 8384 del registro riporta «Sì, firmo» del 03/12 09:24.

## Q3 inventari (FATTO)
- `contrastive_long_sources.build()` serializzato come in __main__ = source_bridge.json byte per byte (45663 B).
- release inventory = RELEASE_SOURCE ff722178... = `contrastive_prepare.source_digest()` sul commit. verify(RELEASE_SOURCE) OK.
- Delta candidato->release (= storico->release): contrastive_run.py, contrastive_long_training.sbatch, ddp_layout.py, ddp_resume.py, run.py.
- FUORI dal digest ma eseguiti/importati dai job: scripts/release/{contrastive_long_jobs,_evidence,_sources,_binding,_readout}.py (il cancello stesso), dati sotto results/infra/... (estimate, plan, prepare_recipes.py eseguito con runpy, cohort, calibration), scripts/slurm/campaign_checkout.sbatch, scripts/submit_job.py e mac_launcher_command.py (sul Mac, dal canonico /Users/.../dev/wearusfm, non dal commit).
- Protezione: sbatch -> lib_code_dir (HEAD == EXPECTED_SHA, checkout pulito incl. untracked); execute() -> require_binding(): HEAD figlio unico del commit rivisto, diff-tree solo `A release_binding.json`, prova git ricostruita (commit/tree/blob) del blocco di review che nomina reviewed_commit e gli SHA di decisions/estimate. Quindi i file fuori digest sono legati via SHA-1 git del commit rivisto. Le costanti *_SHA del cancello vivono negli stessi file e sono protette allo stesso modo. Non c'e' buco, ma la garanzia sul codice del cancello e' git, non il digest: va detto nella review.
- submit_job.py / mac_launcher_command.py: eseguiti dal checkout canonico del Mac (percorso fisso in contrastive_long_jobs.py:132), non dal commit; nessun digest. Protetti solo dal permesso persistente e dalla versione del canonico (fuori area, non verificato).

## Q4 sei ricette e rifiuti (FATTO, mut2.py / mut2.out)
- prepare_recipes.candidate_files(): sei SHA == plan.json; validate_recipe(training, ricevuta vera, run_dir vero) accetta tutte e sei (dose e braccio giusti).
- Release costruite con la funzione VERA J.cell_files (first_phase_pins e require_binding sostituiti solo in memoria; sha degli ingressi remoti sostituito come nel test): validate_release completo ACCETTA le sei celle; time_limit_s = wall-300 (C0 10200/29100, CN 9900/28800, CR 9900/28200).
- 36 mutazioni su CN-19618: tutte rifiutate (sorgente, audit sha, audit_sacct sha/path, calibrazione, coorte, braccio C0/CR, fase, politica DDP None/altra, budget sha, budget_decision_pin, tetto 132, pin decisions, review_pin, tempo release/argomento/None, world 2, workers 5, ingresso scales, campaign assente/altra -> ramo generico che rifiuta per package review, status, config sha, config di altra fase, benchmark scambiati/mancanti, audit/calibration/budget/cohort path verso altri file, run_dir vuota (FileNotFoundError), decisions.json modificato anche se ripinnato nella release, binding assente). Unica accettata: tetto 131.0 float (stesso valore, corretto).
- Test: test_contrastive_long_evidence.py 40 passed; long_entry + long_binding 13 passed.

## Q5 (FATTO)
- Confronti "con se stesso": review_pin (cell_files lo prende da require_binding, poi lo confronta con require_binding) e scientific_decision_pin/audit_sacct (pin() sullo stesso file) sono tautologici in produzione, MA ciascuno e' ancorato altrove: require_binding verifica la prova git del blocco di review; DECISIONS_SHA/BUDGET_SHA costanti; accounting via validate_audit_accounting == report["audit_accounting"] pinnato. Nessun percorso del chiamante e' accettato senza SHA (provati audit, calibration, run_dir, cohort, budget, benchmark).
- Campi mancanti: indicizzazione diretta -> KeyError (fallisce chiuso). Il controllo del tempo e' dentro il ciclo sulle celle dell'estimate, ma l'estimate e' pinnato e contiene sempre la cella.
- I checkpoint.pt dei benchmark non sono verificati (dichiarato nel codice, riga 171): solo digest nel readout pinnato.

## Rilievi
- A1-1 osservazione: scripts/release/ senza __init__.py (namespace package `release`): un modulo/pacchetto regolare `release` altrove in sys.path lo oscurerebbe. Il controllo --validate-only sul login (passo 4) con la stessa venv lo intercetta prima dell'invio. Non verificato sul cluster.
- A1-2 non_bloccante: pose_stats.json e una radice dati su SCRATCH (mtime 2026-11-12, cancellazione a 40 giorni ~22/12). Se una continuazione parte dopo, validate_release fallisce DOPO control.mkdir (contrastive_long_jobs.py:294 vs 307-308) e la cella si chiude. Rimedio operatore: rinfresco di SCRATCH prima delle continuazioni e validate-only sul login subito prima di ogni invio.
- A1-3 osservazione: il codice del cancello (scripts/release/*.py) e i dati pinnati sono fuori dal digest dei sorgenti; protetti da EXPECTED_SHA + checkout pulito + require_binding. Da scrivere nella review.
## Resta / non verificato: vedi output strutturato.
