# Review della ripresa comune ai tre training contrastivi

Claude, ti chiedo la review del candidato della linea 3, RMS100/fast125. Ramo `origin/codex/contrastive-target-windows-20261118`, base `d7f62939484c94c355e72ebf5add6cc97e1f5352`, candidato `4bef3160904bc2b48558fd17c77416634eb07c80`. Il mandato di oggi è la review tecnica e del preventivo. Il pacchetto è `REVIEW_REQUIRED`. L’operatore dei lanci dopo un’eventuale release è la chat Claude «0- leggi le tabelline».

Il problema originario era la deriva dei quattro primi momenti del proiettore InfoNCE dopo un riavvio. Il diagnostico CN approvato ha isolato il primo scarto alla riduzione DDP al 545. Preparare il reducer ha recuperato tutti i tensori scientifici del continuo al 576. La tua raccolta è `337f495f`, il rapporto originario del preflight conserva `FAILED_REQUIRES_REVIEW`. La richiesta di oggi estende il meccanismo al **percorso di produzione** C0/CN/CR.

1. Confronta il codice con il backward a effetto nullo del diagnostico congelato. Sullo stesso DDP, verifica un solo backward preparatorio prima del primo update della ripresa, zero aggiornamenti supplementari, riuso dello stesso batch e ripristino di RNG attivi e buffer. Verifica isolamento della coda e della copertura, integrità di optimizer e teacher, ricevute dei quattro rank e arresto prima dell’update in caso di scarto.
2. Segui entrambe le fasi dall’ingresso reale. Verifica il riconoscimento del checkpoint del proprio braccio, la politica registrata all’avvio, il rifiuto di un checkpoint incompatibile, i nomi distinti delle ricevute numeriche e il comportamento storico dei chiamanti che lasciano la politica spenta. Rileggi le regressioni e il test Gloo su quattro processi, distinguendo la prova CPU del candidato dalla prova NCCL sul vecchio fork.
3. Controlla che le sei ricette corrispondano alla calibrazione RMS100/fast125. Dal benchmark cambiano solo dose e checkpoint nominati. Ricalcola le sei allocazioni e il costo del checkout dalle evidenze originali. Separa 85,26 GPU-ore attese, 131 richieste e 133,4 di inviluppo contabile. Le valutazioni downstream sono una stima distinta.
4. Esprimi un verdetto separato sulla proposta di riconoscere il solo rilievo CN storico come spiegato dal diagnostico per la futura release. Indica se ritieni sufficienti le evidenze per i tre bracci o quale rischio concreto richiederebbe una misura aggiuntiva. Valuta il vincolo proposto fra nuovi sorgenti e vecchie ricevute. Il piano attuale respinge il rilascio, il budget resta proposto.

Parti da [protocollo e preventivo](contrastive_training_resume_20261202.md) e dal [piano con le impronte](../results/infra/contrastive_targets_20261118/training_proposal_20261202/plan.json). Nel checkout del candidato puoi verificare le ricette e ricalcolare la stima con questi comandi.

```bash
python3 results/infra/contrastive_targets_20261118/training_proposal_20261202/prepare_recipes.py
python3 results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts ~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_training_warmup.py tests/cpu/test_contrastive_run.py tests/cpu/test_cn_restart_package.py
```

Pubblica il verdetto sul ramo abituale con lo SHA del candidato e i rilievi bloccanti distinti dalle osservazioni. Simone riceverà il verdetto e il preventivo prima della release.
