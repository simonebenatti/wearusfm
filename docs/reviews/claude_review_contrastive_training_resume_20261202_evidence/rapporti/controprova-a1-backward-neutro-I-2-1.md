# Controprova del rilievo I-2 (a1-backward-neutro)

Esito: il rilievo **regge**. Gravità corretta: **importante**.

## Fatti verificati

1. LETTO: `src/wearusfm/training/ddp_resume.py` righe 65-66. La ricevuta contiene solo `schema`, `arm`, `world_size`, `rank`, `update`, `before`, `after`, `failure`. `before`/`after` sono impronte di stato (pesi, ottimizzatore, runtime contrastivo, buffer, bersagli, RNG, batch) e `grad_none`. Nessun dato sul reducer o sui bucket.
2. LETTO: diff `run.py` (base d7f62939 -> 4bef3160). Il riepilogo aggiunge solo `contrastive_resume_warmup = {policy, checkpoint_step, applied_before_update}`. `grep -rn "rebuilt|ddp_logging|bucket"` su `src`, `scripts/contrastive_run.py` e il nuovo test: nessuna occorrenza legata a DDP. Il percorso di produzione non registra il layout dei bucket da nessuna parte.
3. LETTO: `docs/contrastive_training_resume_20261202.md` riga 16: «La prima applicazione del nuovo codice su CUDA al confine 5.000 rimane da osservare.» Il documento stesso riconosce la lacuna.
4. LETTO: il diagnostico del 27/11 registrava invece i bucket (`run/warm/trace-*.ddp.jsonl`, `run/warm/observation.rank*.json` contengono campi rebuilt/bucket). La prova CUDA esiste quindi solo per CN al fork 544, non per il codice di produzione né per C0 e CR.
5. ESEGUITO (CPU, Gloo, un processo, 6 Linear, `bucket_cap_mb=0.01`, torch 2.14): `_get_ddp_logging_data()` dopo i backward 1..4 dà `has_rebuilt_buckets` = None, 0, 1, 1 e `rebuilt_bucket_sizes` = None, None, sei bucket, sei bucket. Il ritardo di un'iterazione è confermato. Una lettura va fatta al passo dopo, come dice il revisore.

## Tentativi di confutazione falliti
- Nessun altro artefatto di produzione (summary, metrics, profilo numerico) attesta i bucket.
- La neutralità attestata dalla ricevuta non implica la ricostruzione: un backward neutro che non ricostruisse i bucket passerebbe lo stesso il controllo `before == after`.

## Gravità
Non è bloccante: non cambia il risultato e non fa fallire i job. È una lacuna concreta a costo quasi nullo, su cui poggia l'accettazione del rilievo FAILED_REQUIRES_REVIEW. Conviene chiuderla prima della release: «importante».

## Non verificato
Comportamento su CUDA/NCCL e torch 2.2 di Leonardo (la nota di memoria del progetto indica lo stesso ritardo su torch 2.2, non riverificato qui).
