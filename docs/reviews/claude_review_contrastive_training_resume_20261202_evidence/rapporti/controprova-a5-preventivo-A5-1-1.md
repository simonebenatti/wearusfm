# Controprova del rilievo A5-1 (uscite su WORK invece che su SCRATCH)

Esito: il rilievo regge. Gravità corretta: importante.

## Che cosa ho controllato

LETTO, nel clone del candidato 4bef3160:
- `docs/contrastive_training_resume_20261202.md` (letto per intero). Non c'è nessuna radice per uscite, checkpoint o log. Le parole SCRATCH e WORK non compaiono. Il documento rimanda la release eseguibile a un "futuro adattamento" e chiede di archiviare con SHA i due file della prima fase.
- `results/infra/.../training_proposal_20261202/plan.json`: nessun campo per la radice o per i log (grep su root/out/scratch/work/log: nessuna voce pertinente).
- `scripts/contrastive_job.py:82-85`: l'uscita deve stare sotto `$WORK/wearusfm_runs` e sotto `fresh_root`, altrimenti `'fresh output below WORK/wearusfm_runs required'`. `preflight_plan.json:303` fissa `fresh_root = /leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/contrastive_targets_20261118`.
- `scripts/slurm/contrastive_preflight_gpu.sbatch:12-13`: i log vanno in `/leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/`.
- Precedente: `results/infra/tokenizer_execution_20261103/19618/T100-G/receipt.json:6,10` ha i checkpoint di T100-G sotto `/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/runs/`.
- Istruzione del 27/11: è registrata nella memoria di progetto (`project_storage_scratch_purge.md`, sezione "27/11/2026"): Simone disse «le prossime cose salvale su scratch». Vale per tutte le linee. Uscite sotto `/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/{results,logs}`. Motivo: `$WORK` a circa 29,5 GiB dalla quota il 02/12.
- ESEGUITO: `git grep` di "salvale"/"su scratch" sui rami locali e sul clone. L'istruzione del 27/11 non risulta né nel ramo di GPT né in `docs/decisioni.md` del candidato. Quindi GPT probabilmente non la conosce, e nel protocollo manca.

## Tentativo di confutazione

1. "Il wrapper che impone WORK non serve ai training". È vero: `contrastive_job.py` accetta solo `status == APPROVED_FOR_PREFLIGHT`, celle del preflight e allocazioni fisse (1800 s per le modalità GPU, riga 17). Lo sbatch usa `boost_qos_dbg`, 30 minuti. Non può lanciare job da 8 ore. Per i training serve comunque un nuovo ingresso. Questo precisa il rilievo: quel wrapper non "impone" WORK ai training. Però non lo confuta, perché il candidato non propone un altro ingresso e non fissa una radice. L'unico modello esistente scrive su WORK.
2. "Nessun job parte con questo candidato". È vero: `training_approved=false`, e il documento chiede una release separata. Per questo il rilievo non è bloccante sul diff di codice. Resta però una lacuna concreta da chiudere prima della release. Sono circa 5 GB di checkpoint su un WORK a circa 30 GiB dalla quota condivisa, con una regola esplicita di Simone.

Non ho rifatto la stima di 1,70 GB per braccio. Il suo ordine di grandezza non cambia l'esito.

## Correzione

Il protocollo e la release devono fissare la radice delle uscite e dei log in `$SCRATCH/wearusfm_runs/{results,logs}`. Va adattato l'ingresso di training, che oggi non esiste. Bisogna anche prevedere la copia o il rinfresco dei checkpoint 5.000 e 19.618, per proteggerli dalla cancellazione a 40 giorni.
