# Revisore a1: il backward preparatorio di produzione a confronto con il diagnostico congelato

Candidato `4bef3160`, base `d7f62939`. Il clone è stato usato in sola lettura (alla fine `git status` è pulito). Gli esperimenti sono girati su un albero estratto con `git archive` in `agents/a1-backward-neutro/albero`, poi cancellato. Script e uscite sono in `agents/a1-backward-neutro/tools/`.

## Sintesi

Il codice di produzione (`ddp_resume.prepare_reducer` e il punto di chiamata in `run.py`) corrisponde riga per riga a `null_backward` e a `snapshot` del diagnostico congelato.
- `_rng` è uguale a `rng_states`.
- Il ripristino è lo stesso: `zero_grad(set_to_none)`, buffer, Python, NumPy, Torch CPU e CUDA del dispositivo.
- C'è lo stesso `deepcopy` del runtime.
- `_boundary` ha le stesse 14 chiavi di `snapshot`, verificate sulle ricevute vere del 27/11 e su quelle prodotte dal codice candidato.

Le differenze vanno tutte verso la produzione:
- niente comm hook;
- un fallimento del backward non solleva un'eccezione: va in ricevuta e poi in STOP collettivo;
- c'è la raccolta fra i rank prima dell'aggiornamento.

Non ho trovato rilievi bloccanti.

Il rilievo principale è un altro. Il test CPU di produzione verifica la neutralità del passaggio, ma non il suo scopo, cioè la disposizione dei bucket. Sulla CPU questa disposizione si può osservare: l'ho riprodotta. Con il preparatorio, il primo backward vero dopo la ripresa usa gli stessi 5 gruppi del continuo; senza, ne usa 2.

## Comandi eseguiti e uscite essenziali

1. Test di base, ESEGUITO: `pytest tests/cpu/test_contrastive_training_warmup.py` sull'albero estratto. Esito: `1 passed in 14.01s`.
2. Mutazioni, ESEGUITO: `tools/mutate.py`, uscita in `tools/mutations.txt`. Ho provato 19 mutazioni: 11 sono rilevate, 8 sopravvivono.
   - Rilevate: M01 senza ripristino dell'RNG CPU; M04 senza deepcopy; M05 senza zero_grad; M06 con due backward; M07 senza raccolta fra rank (rilevata solo per timeout, 103 s); M11 senza backward; M12 con il preparatorio senza contrastivo; M13 con il preparatorio anche alla partenza da zero; M14 con il preparatorio a ogni passo; M15 con la ricevuta sovrascrivibile; M18 senza break dopo un fallimento.
   - Sopravvissute:
     - M02 e M03 (senza ripristino di NumPy e di Python) e M08 (senza ripristino dei buffer). Sono equivalenti: il forward non consuma questi generatori e non modifica buffer. L'impronta al confine li coprirebbe comunque.
     - M09 (senza controllo del confine) e M10 (impronta senza optimizer né runtime). Manca un test negativo che alteri lo stato.
     - M16 (fallimento del backward preparatorio ignorato). Nessun test prova un fallimento nel passaggio preparatorio.
     - M17 (grad_diag forzato a falso nel preparatorio). È equivalente al passo testato e anche al 5.001 della produzione.
     - M19 (preparatorio in eval mode). Il test non vede se il grafo del preparatorio coincide con quello vero.
3. Disposizione dei bucket, ESEGUITO: `tools/exp_buckets_a1.py`. Quattro rank Gloo, braccio CN, `bucket_cap_mb=0.02`, comm hook che registra i parametri di ogni bucket. Uscita:
   ```
   full bucket per backward: [[98, 8], [24, 26, 23, 8, 25], [24, 26, 23, 8, 25], [24, 26, 23, 8, 25]]
   warm bucket per backward: [[98, 8], [24, 26, 23, 8, 25], [24, 26, 23, 8, 25]]
   cold bucket per backward: [[98, 8], [24, 26, 23, 8, 25]]
   caldo: True  freddo: False
   ```
   Sulla CPU si riproduce lo stesso meccanismo visto su CUDA: 2 gruppi nel primo backward dopo la costruzione, poi la disposizione di regime. Con il preparatorio, il primo aggiornamento vero ha la disposizione del continuo; senza, no.
4. Chiavi delle ricevute, ESEGUITO. Le ricevute `boundary.rank*.json` del 27/11 (warm e ordinary, 8 file) hanno before uguale ad after_warmup su tutti i rank e `grad_none` vero. La ricevuta di produzione `ddp_resume_warmup.step0000003.rank0.json` ha le stesse 14 chiavi in `before`.
5. `_get_ddp_logging_data`, ESEGUITO su un modello giocattolo. `has_rebuilt_buckets` e `rebuilt_bucket_sizes` compaiono con un'iterazione di ritardo: sono `None` / `0` dopo il secondo backward e `1` dopo il terzo.

## Rilievi

### I-1 (importante): il test non verifica lo scopo del preparatorio
Dove: `tests/cpu/test_contrastive_training_warmup.py`.

Il test conta i backward e confronta i checkpoint. Sulla CPU, però, la disposizione dei bucket non cambia i numeri: un preparatorio che non prepara nulla o che usa un grafo diverso passa lo stesso. M11 è rilevata solo dal contatore dei backward; M19 sopravvive.

L'esperimento 3 mostra che la disposizione dei bucket è osservabile sulla CPU.

Correzione: nel test, registrare i parametri per bucket con un comm hook e `bucket_cap_mb` piccolo, solo nel wrapper di test. Poi asserire che il primo backward vero dopo la ripresa ha la disposizione del passo corrispondente del continuo. Serve anche un controllo negativo senza preparatorio.

### I-2 (importante): nessuna prova CUDA del meccanismo al 5.001 nelle ricevute
Dove: `ddp_resume.py`, ricevuta, righe 65-69. Documento: `docs/contrastive_training_resume_20261202.md`, riga 16.

La ricevuta attesta che il passaggio non ha alterato lo stato. Non attesta che il reducer abbia ricostruito i bucket prima dell'aggiornamento 5.001. Il documento riconosce che la prima applicazione su CUDA resta da osservare.

Proposta: aggiungere alla ricevuta, o al riepilogo, un'attestazione a costo nullo. Per esempio:
- il numero e la composizione dei bucket letti al passo seguente da `_get_ddp_logging_data()`, che però ha un'iterazione di ritardo (comando 5);
- oppure il conteggio dei bucket del primo backward vero.

Così la lettura a 5.001 non dipende solo dall'analogia con il fork a 544.

### M-1 (minore): il messaggio di fallimento del backward può essere sovrascritto
Dove: `ddp_resume.py`, righe 63-64.

Se il backward preparatorio restituisce un fallimento e il confine differisce, il messaggio del backward viene sostituito da «neutral DDP backward changed the scientific boundary». L'arresto avviene comunque.

Correzione: concatenare i due motivi.

### M-2 (minore): due rami del guardiano non hanno un test negativo
Dove: `ddp_resume.py`, righe 63-64 e 47-48.

Il controllo del confine (M09) e il fallimento restituito da `_accumulate_terms` nel preparatorio (M16) non hanno un test negativo. L'unico controllo negativo è la ricevuta preesistente.

Correzione: aggiungere due test negativi.
- Un buffer alterato nel forward, oppure un generatore NumPy consumato: deve dare STOP su tutti i rank, con il checkpoint invariato.
- Un `_accumulate_terms` che restituisce un fallimento solo nel preparatorio: deve dare STOP collettivo.

### N-1 (nota): una ripresa dallo stesso 5.000 dopo un crash tecnico si ferma
Dove: `ddp_resume.py`, riga 68 (`open("x")`), e `run.py` (STOP per `numerical_failure`).

Supponiamo che la continuazione cada per un guasto tecnico fra 5.001 e 5.500, prima del primo checkpoint successivo. Una nuova ripresa dallo stesso 5.000 trova le ricevute: si ferma e scrive STOP con un motivo classificato come numerico. Poi `validate_resume` rifiuta la cartella perché c'è STOP.

Questo è coerente con «nessun retry cieco», ma la procedura di un retry rivisto non è scritta: archiviare le 4 ricevute e lo STOP.

Proposta: una riga nel protocollo.

### N-2 (nota): eccezione dentro il preparatorio su un solo rank
Il rank che solleva l'eccezione ripristina lo stato (`finally`) ed esce. Gli altri restano fermi nelle collettive del backward o in `all_gather_object` fino al timeout NCCL predefinito: `init_process_group("nccl")` è chiamato senza timeout, in `contrastive_run.py`, riga 351. Nessun checkpoint viene scritto, perché non c'è `save` sui percorsi d'uscita per eccezione. Il rischio è lo stesso di qualunque passo del trainer: non è nuovo.

Una ricevuta non scrivibile (`OSError`) e un confine diverso su un solo rank vengono invece raccolti. Fermano tutti i rank prima del forward vero, senza checkpoint né metriche. Il test lo conferma con la ricevuta preesistente sul rank 2: i byte di `checkpoint.pt` sono uguali e `metrics.jsonl` è vuoto. Il checkpoint con nome `checkpoint_step0005000.pt`, creato da `keep_checkpoints=[5000, 19618]`, resta comunque separato.

### N-3 (nota): differenze di contesto fra diagnostico e produzione
- **Comm hook.** Il diagnostico montava `ReductionObservation` (registrato nel dispatch prima del preparatorio, con media propria). La produzione usa la riduzione predefinita, la stessa del training continuo di riferimento. La produzione è quindi più vicina al riferimento del diagnostico.
- **Diagnostiche di gradiente.** Al 545 erano attive (finestra densa 513-576, quindi `global_gradients` con `autograd.grad` e `all_reduce`). Al 5.001, `wants_gradients(5000)` è falso: 5001 % 100 ≠ 0, 5001 non è in `grad_steps` ed è fuori dalla finestra densa. Anche `grad_diag` è falso (5001 % 500 ≠ 0). Lo stesso vale per ogni ripresa a un multiplo di 500. `autograd.grad` non passa dagli hook di DDP; l'influenza sull'ordine di prontezza dei gradienti è dedotta, non misurata.
- **Cartella.** Il diagnostico ripartiva in una cartella nuova; la produzione riparte nella stessa. Le ricevute hanno nomi per aggiornamento e il profilo numerico ha un nome distinto (`numeric_profile.resume19618`). I file della prima fase vanno archiviati prima, come dice il documento alla riga 35.

## Risposte ai sette punti

1. C'è un solo backward preparatorio, eseguito solo se `restart_step == step and step > 0` e soltanto al primo passo della ripresa. Non c'è nessun `opt.step`, EMA, `commit`, incremento del passo, metrica o `before_update` nel percorso del preparatorio: LETTO in `run.py` e `ddp_resume.py`. ESEGUITO: M06, M13 e M14 sono rilevate, e il contatore dà 3 backward contro 2 aggiornamenti.
2. Il preparatorio riusa `micros` e la `batch` già preparati. Fra `prefetcher.next()` e l'aggiornamento non c'è nessun `fetch`. Il thread di prefetch resta avanti di uno, come sempre, e non estrae numeri casuali (docstring di `_Prefetcher`). L'impronta degli ingressi entra nel confine; il test confronta lo `stream` del checkpoint.
3. Sono ripristinati Python, NumPy, Torch CPU, CUDA del dispositivo e buffer. Il dropout muscolare usa il generatore globale (`generator=None`, `channel_identity.py`, riga 60), quindi è coperto. Il checkpointing è `use_reentrant=False`, che preserva l'RNG.
   Restano fuori dall'impronta:
   - lo stato interno del reducer DDP, che è voluto;
   - la cache di autocast, svuotata all'uscita;
   - l'allocatore CUDA e la memoria di picco: cambia il valore `gpu_max_memory_gib` del riepilogo, senza effetto scientifico;
   - l'autotuning cuDNN (non letto se attivo);
   - il flag `training` dei moduli (M19).
   Non ho trovato contatori o cache Python nei forward dei moduli (grep sui pattern `self.(last|cache|count|calls|n_)`).
4. `vars(runtime)` dopo `prepare` contiene: `cfg` (dataclass congelata), `queue` (le chiavi sono copie CPU), `pending=None`, `ids`, `step`, `global_ids`, `expected_datasets`, `coverage`, `coverage_reports`, `failure_reason`, `_next_coverage`, `failed_coverage_report`. Non ci sono riferimenti al modello o al gruppo di processi: le collettive usano il gruppo predefinito, non memorizzato. Il `deepcopy` isola tutto; M04 è rilevata. Su una ripresa `pending_stats` non esiste ancora.
   Su torch 2.2 la copia riguarda solo tensori foglia CPU caricati dal checkpoint, quindi non vedo ostacoli: dedotto, non eseguito su 2.2.
5. L'impronta copre: state_dict di studente e teacher (con i buffer persistenti), tutti i buffer, `opt.state_dict()` (momenti, step e `lr` dei gruppi), stato serializzato e temporaneo del runtime, ingressi, target delle ancore, quattro RNG e `grad_none` dei parametri. Resta fuori quanto elencato al punto 3.
6. Ricevuta per rank, `all_gather_object` e break collettivo prima del forward vero; non c'è `save` dopo uno stop numerico. ESEGUITO: M07 (senza raccolta) porta a un blocco fino al timeout; M18 è rilevata. I casi senza test sono in M-2; l'eccezione su un solo rank è in N-2.
7. Vedi N-3.

## Non verificato

- Tutto ciò che richiede CUDA e NCCL: il ripristino dell'RNG CUDA (sulla CPU `rng_torch_device` è None, quindi le sue mutazioni non si possono provare), l'effettiva ricostruzione dei bucket al 5.001 sul modello 30M con bf16, i tempi e la memoria del preparatorio.
- Il comportamento di `deepcopy` e `state_sha256` sul torch 2.2 del cluster.
- L'influenza delle diagnostiche di gradiente del 545 sull'ordine di prontezza.
- L'eventuale autotuning cuDNN.
