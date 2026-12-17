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

## Seguito della review del 17 dicembre

**G-1.** [Verdetto indipendente](https://github.com/simonebenatti/wearusfm/blob/da5dc074c2d8997b47fd8607192f550b5aa3f56e/docs/reviews/claude_review_backbone_delta_20261217.md) di Claude, sessione «0- leggi le tabelline» identificata nel documento come «Claude 2» della richiesta. Commit di Simone Benatti con coautore Claude Opus 5.5. Autorizzati tecnicamente checkout, collaudo e training del solo SHA `654ae34e02b82d2b25b30e60c189c68fb540418b`. Il documento non autorizza la valutazione né l'integrazione dei nuovi strumenti.

Rilevazione preliminare locale delle 19:38 CET, senza invii, dopo aggiornamento di origin. File invariato rispetto alla punta `0f429231ae30f5ccd2cf88ddf85b2ec0ab50ecb7`, SHA256 del documento `303b9d1aab0835fe7d0024ee0a46888a46d25048c437b1b141244de0148432d9`. Il parere precedente `9421d090` e la richiesta GPT sono distinti dal verdetto.

```text
git branch -r --contains da5dc074c2d8997b47fd8607192f550b5aa3f56e
  origin/claude/scaling-49046-ops-20261123
```

Usare `REF=da5dc074c2d8997b47fd8607192f550b5aa3f56e:docs/reviews/claude_review_backbone_delta_20261217.md`. **Ripetere** fetch, verifica del ramo, commit, documento e rilievi successivi prima di ogni passo. Conservare output effettivo, data, punta e hash del documento assieme alle evidenze della fase. Il riscontro preliminare non sostituisce quelli al momento degli invii. Scartare l'invio in caso di revoca, dubbio o ascendenza non verificabile. Usare il worktree di training con sole modifiche documentali e ricevute rispetto al deploy. La guardia automatizzata G-1 è destinata a una versione successiva, su ramo distinto.

**O-2, prima del benchmark.** Dopo il checkout positivo verificare una volta sulla CPU di Leonardo l'inizializzazione sotto il profilo di produzione, in sola lettura. Sul login usare un thread e limite inferiore a dieci minuti CPU, solo se la politica vigente lo permette. Dalla radice del checkout usare `code_dir_setup` come nello sbatch, moduli `profile/deeplrn` e `cineca-ai/4.3.0`, ambiente `$WORK/venv_wearusfm`, `PYTHONDONTWRITEBYTECODE=1`, un thread per OMP, MKL e OpenBLAS, `ulimit -t 480` in una sottoshell e `python3 -B scripts/backbone_delta_check.py --require-cohort`. Conservare JSON, codice d'uscita, versioni e SHA. In caso di discordanza o indisponibilità della prova, non consumare l'ID del benchmark. Un eventuale job CPU separato non è tra i quattro ID rilasciati. La verifica su ciascun rank rimane obbligatoria.

**Recupero.** Lo sbatch non intercetta SIGTERM/SIGKILL e non richiede USR1. Una ricevuta assente o un flag walltime falso non certificano la conclusione. GPT riconcilia l'ID col ledger e sacct, conserva log, stato e hash di entrambi gli archivi, quindi identifica l'ultimo confine verificato. Mai riusare un ID, sovrascrivere una directory o riprendere da un checkpoint mobile parziale. Se si guasta il collaudo o il primo training, un'eventuale ripetizione riparte da zero. Per il secondo segmento considerare solo il padre a 19.618 archiviato, previa verifica completa della copia nominata e della ricevuta. Se la copia su SCRATCH è già stata modificata, conservarla come prova, senza usarla. GPT prepara diagnosi e costo incrementale, Claude rivede l'eventuale modifica, Simone decide il recupero extra. Riservare per una proposta futura `DELTA-<fase>-r1-<AAAAMMGG>` con nuove radici `backbone_delta_20261217_r1_<AAAAMMGG>` su SCRATCH e WORK e checkout separato. Sono convenzioni per un nuovo piano, **non** opzioni eseguibili del codice congelato.

**O-1 e O-3.** Il limite più stretto corrisponde a circa 1,576 s per aggiornamento per la ripresa. Sullo storico C0 il calcolo prudente è 1,285 s, margine circa 23%. Se la proiezione supera un tetto, fermare la catena senza correggere a mano la ricevuta. Per il saldo del 16/12, 1.362.027 ore erano consumate. Il residuo risultava 637.973 ore e 155.745 nel mese. Rileggere i valori prima di inviare. Lo stato storage pubblicato a `ba906dcc` non garantisce né il login né una finestra libera. Verificare con il responsabile storage lo stato degli scambi prima del checkout e di ogni invio. La prima esposizione potenziale è il 22/12. Controllare radici, checksum inclusa pose_stats, conservazione per coda e durata delle fasi e margine di spazio. Se non coperti, attendere. Nessuna riscrittura o lettura di massa per modificare date.

**C-1.** Simone ha [approvato i criteri il 17/12](https://github.com/simonebenatti/wearusfm/blob/bef7ae04e71b49b88aec96806176450fa11bc3bb/docs/decisioni.md#L8495). Il via copre collaudo e, se positivo e nei limiti del piano, entrambi i segmenti del training. Su richiesta di Simone la ripresa si effettua in una sessione manuale, senza controlli automatici in background. Il collaudo non prende decisioni di efficacia né usa i dati dei 15 utenti.

Dopo il collaudo positivo includere nella release i seguenti riferimenti e verificarli su origin prima dei due invii di training.

| Campo | Commit |
|---|---|
| `criteria_commit` | `f4efafb01a24f9f03491f5527364c4b27ad0f92c` |
| `criteria_signature_commit` | `bef7ae04e71b49b88aec96806176450fa11bc3bb` |

### Diagnostica A-1 prespecificata per la valutazione separata

La frequenza di cambi dei canali stimata da Claude proviene da simulazioni. Non misura cosa il ramo abbia imparato. Fissare per 19.618 e 49.046 lo stesso pannello dei primi 8 esempi di train per ciascuno dei quattro rank come in `channel_check`, stessa ricetta di mascheramento, ordine, seme e maschere. Archiviare gli hash di chiavi e maschere, con supporti e conteggi. Usare il teacher EMA in eval senza aggiornamenti. Per ogni esempio confrontare encode completo ed encode con le maschere dello studente applicate agli stessi segnali. Non modificare la valutazione primaria, che resta senza maschere.

- Campionare z dopo l'ottavo blocco globale e prima della somma e della LayerNorm. Campionare δ come uscita del percorso locale nello stesso forward. Sul supporto comune dei quattro centri validi, calcolare per ciascun modo √(Σ‖δ‖² / Σ‖z‖²) e √(Σ‖δ_maschera − δ_completo‖² / Σ‖z_completo‖²). Sommare tutte le componenti negli stessi slot, centri ed esempi in FP64. Denominatore nullo o gruppo vuoto rende il valore non valutabile. Niente divisione per il ramo nullo di C0.
- Separare canali visibili cambiati o stabili sui quattro centri, contare a parte le posizioni supportate solo nel completo. Riportare anche eventuali cambi nella fascia estesa di due patch per lato, distinguendo i bordi. La stabilità dei centri non esclude l'effetto delle maschere sulle finestre sovrapposte. Riportare per entrambe le architetture la variazione RMS delle predizioni in gradi fra i due encode sulle celle valide comuni. Nessuna soglia decisionale o adattamento sulla diagnostica.
- P-1 prima di interpretare i punteggi, confrontare con C0 le sequenze cumulative di origini, traducendo gli indici con origin_sessions, a 5.000, 19.618, 39.237 e 49.046. P-2 e P-3 controllare a posteriori che ciascun peso del ramo nel teacher si sia mosso dall'inizializzazione, con momenti di Adam associati per nome. Non trasferire gli indici numerici di C0.
- Per entrambi i modelli riportare anche correlazione centrata ρ, rapporto delle varianze r e termine di ampiezza (√r − ρ)². A parità di supporto E_dyn = 1 − ρ² + (√r − ρ)² quando queste misure sono definite. Più eventi sopra soglia o una maggiore escursione non provano da soli un migliore inseguimento.
