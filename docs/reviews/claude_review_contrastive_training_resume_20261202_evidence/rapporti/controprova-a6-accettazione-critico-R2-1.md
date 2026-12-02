# Controprova del rilievo R2 (a6-accettazione-critico)

Esito: il rilievo regge. Gravità corretta: importante.

## Fatti controllati (ESEGUITO, sola lettura nel clone)
- `preflight_readout.json.gz` decompresso e letto con python -I: `arms.C0` ha le chiavi
  ratios, resources, evidence_sha256, full_batch_gpu_peak_gib, numeric_profile; **nessuna `resume`**.
  CN e CR hanno `resume`. `failure_reasons` = solo «CN: common-checkpoint historical bounds or invariants failed».
  Anche `reloads_execution_20261121/` contiene solo CN_A, CN_B, CR_A, CR_B. Quindi C0 non ha mai avuto una ripresa su CUDA: vero.
- `scripts/contrastive_run.py` righe 369-373: `trace_resume_updates` entra solo con `a.stage == "benchmark"` e braccio CN/CR. Vero.
- `src/wearusfm/training/ddp_resume.py` righe 40-78 (`prepare_reducer`): la ricevuta scrive schema, braccio, rank, update,
  impronte `before`/`after` e `failure`. Nessun campo su bucket o gruppi DDP (grep di «bucket» e «reducer» senza riscontri
  di registrazione). La ricevuta prova quindi la neutralità, non l'efficacia. Vero.
- Protocollo `docs/contrastive_training_resume_20261202.md` riga 16: «La prima applicazione del nuovo codice su CUDA al confine
  5.000 rimane da osservare». Il documento stesso ammette la lacuna su CUDA.

## Tentativo di confutazione
- Unica attenuante: la lacuna CUDA è dichiarata nel protocollo, quindi non è nascosta. Ma il protocollo non dice che C0 non ha
  ripresa CUDA e non prevede alcuna registrazione che mostri, al 5.001, che il riscaldamento abbia agito. Il rilievo resta valido.
- Non ho rifatto l'esperimento CPU/Gloo del revisore né i numeri CR/CN (0,604%, 1,3165%): non servono a decidere il fatto
  principale, che è confermato dalle fonti.

## Gravità
Importante, non bloccante: il riscaldamento è neutrale per costruzione (verificato dalla ricevuta), quindi nel caso peggiore
la continuazione si comporta come una ripresa ordinaria, cioè il caso già noto e misurato; non spreca i job né viola regole.
Conviene però chiudere prima della release una delle due vie proposte (B è a costo zero).

## Non verificato
Tutto ciò che richiede CUDA/NCCL.
