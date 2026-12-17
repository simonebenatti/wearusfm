# Collaudo e training del residuo temporale · 17 dicembre 2026

**Codice congelato** `654ae34e02b82d2b25b30e60c189c68fb540418b`, ramo `codex/backbone-delta-20261217`. [Obiettivo e ricetta](backbone_delta_20261217.md) e [richiesta per Claude 2](prompt_claude2_backbone_delta_20261217.md). Simone ha autorizzato la sola residuale, dopo verifica di Claude 2. Prima del verdetto favorevole nessun deploy, checkout o job. GPT è l'unico operatore. Gli altri rami restano indipendenti. Nessuna prova del tokenizer o del mescolamento spaziale. Non cambiare dati, target o loss.

## Sequenza e risorse

| ID nel ledger | Calcolo | Walltime massimo | Condizione di partenza |
|---|---|---:|---|
| DELTA-checkout-20261217 | 4 CPU, 2 GiB | 4 min | Review favorevole del codice, deploy verificato e precondizioni operative |
| DELTA-bench-20261217 | 4 GPU, 32 CPU, 240 GiB | 60 min | Checkout completo e verificato |
| DELTA-train-start-20261217 | 4 GPU, 32 CPU, 240 GiB | 12 h | Benchmark positivo e preventivo misurato pubblicato |
| DELTA-train-resume-20261217 | 4 GPU, 32 CPU, 240 GiB | 17 h | Checkpoint 19.618 verificato, stessa versione e preventivo |

Un nodo per volta, nessun reinvio automatico. Il collaudo usa il train reale, passa da zero a 544, riparte a 545 e termina a 576. Tiene separati checkpoint, metriche e archivio. Il training principale inizia nuovamente **da zero** con WSD a 49.046. Mantiene i checkpoint a 5.000, 19.618, 39.237 e 49.046. C0 ha avuto segmenti operativi diversi. Verificare anche la sequenza dei dati, la neutralità del backward di riavvio e la continuità del layout DDP. Non assumere uguaglianza della traiettoria numerica. Nessuna selezione del modello a 19.618.

Stima di riferimento per il solo training di 14 h 10, circa 56,7 GPU-ore. Il preventivo del candidato si calcola dal primo tratto del benchmark. Prendere il massimo tra 1,05 s, la mediana dal nono passo e il tempo del trainer diviso 544. Per 19.618 e 29.428 aggiornamenti moltiplicare il tempo stimato per 1,30, aggiungere 900 s e arrotondare ai 5 minuti superiori. Le prime 32 iterazioni della ripresa servono alla verifica tecnica. Non stimare il training dalla loro velocità. Massimo teorico di prenotazione, incluso collaudo, 120 GPU-ore e 960 core-ore GPU più 0,27 core-ore checkout. Il tetto protegge da una proiezione anomala. Si prenota il calcolo misurato, non l'intero tetto. Valutazioni escluse.

## Prima di ciascun passo

1. Leggere AGENTS.md e «Un solo via per le tre chat e i loro launcher» nel CLAUDE.md canonico. Controllare su origin la review indipendente pubblicata da Claude 2. Leggerla per intero, verificare che corrisponda al codice e che non esistano rilievi bloccanti successivi. Fissare `REF` nel formato `SHA_REVIEW:docs/reviews/file.md`. Il preparatore richiede una riga di approvazione per lo SHA completo. In caso di correzioni al codice congelare un nuovo SHA e rinnovare la review prima di procedere.
2. Verificare ledger e file di stato in `~/wearusfm_local/jobs`, ricevute, coda, disponibilità e manutenzione, saldo e risorse al netto degli impegni delle altre campagne. Verificare con lo stato pubblico dello storage che non siano in corso scambi a coda libera. Tenere un margine di 40 GiB su WORK oltre ai fabbisogni concorrenti e riservare 10 GiB su WORK e 15 GiB su SCRATCH per questo piano. Rivedere input, radici, checksum e durata di conservazione per la finestra effettiva. Fare riferimento al [piano storage e dati](contrastive_49046_plan_20261216.md). Se la copertura è incerta, sospendere per verifica. Non cambiare file o date di accesso per la conservazione.
3. Pubblicare solo lo SHA operativo via `git push leonardo SHA:refs/heads/deploy/backbone-delta-20261217` una volta e verificare lo SHA con ls-remote. Checkout atteso in `$WORK/wearusfm_campaigns/backbone-delta-20261217`. Dopo il checkout controllare HEAD, pulizia e sola lettura. Non operare sul canonico. Per ogni dipendenza chiedere un accounting recente con `ssh leonardo sacct -X -n -P -j ID -o JobIDRaw,JobName%64,State,ExitCode`, una sola riga COMPLETED 0:0 conforme al ledger, conservata in un file locale di età inferiore a 5 minuti. Raccogliere a parte i tempi e consumi effettivi. Ogni esito ambiguo richiede riconciliazione.
4. Dalla radice pulita usare il [preparatore](../scripts/backbone_delta_jobs.py) con Python della venv locale. I comandi sotto generano soltanto il JSON del preparatore canonico. Passare i campi `cmd` e `workdir` direttamente allo strumento di esecuzione per un solo invio alla volta. Verificare poi ID e avvio. Mai sbatch diretto. Nessun comando di preparazione esegue un invio.

```bash
SHA=654ae34e02b82d2b25b30e60c189c68fb540418b
python3 scripts/backbone_delta_jobs.py command checkout --sha "$SHA" --review "$REF"
python3 scripts/backbone_delta_jobs.py command bench --sha "$SHA" --review "$REF" --accounting "$ACCT_CHECKOUT"
python3 scripts/backbone_delta_jobs.py command train-start --sha "$SHA" --accounting "$ACCT_BENCH" --receipt "$BENCH"
python3 scripts/backbone_delta_jobs.py command train-resume --sha "$SHA" --accounting "$ACCT_START" --receipt "$START"
```

## Verifiche e pubblicazione

Prima del calcolo, il nodo ricontrolla i file delle sessioni eleggibili e i pin della ricetta. Il [driver](../scripts/backbone_delta_train.py) verifica parità con C0 su Leonardo, profilo numerico, SHA dei dati e inizializzazione. La differenza fra Mac e coorte di produzione rimane da diagnosticare se si ripresenta sul nodo. I [controlli](../scripts/backbone_delta_gate.py) verificano quattro rank, 272 tensori, stati di Adam ed EMA, continuità e ordine delle prime 576 finestre di batch contro il benchmark C0. Si controllano tutte le metriche e il prefisso alla ripresa. Arresto se il picco supera 36 GiB per GPU in collaudo, se il tempo supera i tetti o se un controllo fallisce. Leggere il rapporto sui cambi di canali visibili sui 32 esempi di train. Per ogni gruppo aggregare le medie quadratiche pesate per n, tenendo distinti il segnale con maschere, quello completo e la differenza. Diagnostica descrittiva, priva di soglia scientifica.

Output su `$SCRATCH/wearusfm_runs/backbone_delta_20261217/{bench,train}`. Le ricevute `phase_receipt.json` in `$SCRATCH/wearusfm_runs/backbone_delta_20261217/control/CELLA/` e `$WORK/wearusfm_runs/archive/backbone_delta_20261217/CELLA/` devono essere identiche, PASSED, con hash, ID e step verificati per ogni job GPU. Le variabili BENCH e START indicano copie locali esatte delle ricevute bench e train-start. Conservare su Git evidenze sintetiche e accounting, mai i pesi.

Dopo il collaudo pubblicare in `results/infra/backbone_delta_20261217/training_release.json` i campi `deploy`, `benchmark_sha256` (file ricevuta), `estimate` (oggetto integrale di observations.estimate), `verdict` APPROVED, `review_commit` e `review_path` della review verificata. Commit, push, verifica SHA prima del training. I pin di inizializzazione, layout, release e ricevute devono rimanere validi per le due fasi. Al termine pubblicare consuntivo, risultati tecnici e riferimenti ai checkpoint, aggiornare decisioni e le due sezioni del registro. Tenere la valutazione sui 15 utenti separata dal collaudo.

Verifica locale del pacchetto con 37 test CPU in `tests/cpu/test_backbone_delta*.py`, due test di riavvio a quattro processi in `tests/cpu/test_contrastive_training_warmup.py` con Gloo su lo0 e controllo sintattico dello sbatch. I test su CPU non attestano un esito GPU.
