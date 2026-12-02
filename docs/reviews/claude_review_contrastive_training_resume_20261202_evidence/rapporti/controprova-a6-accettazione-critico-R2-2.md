# Controprova di R2 (a6-accettazione-critico) — secondo controprovatore

Esito: il fatto regge, la gravità no. Gravità corretta: **minore** (non «importante»).

## Fatti verificati
- ESEGUITO: in `preflight.json` (decompresso dal revisore) la voce `resume` vale `None` a livello radice. La cartella
  `reloads_execution_20261121/` contiene solo CN_A, CN_B, CR_A e CR_B. Quindi C0 non ha mai avuto una ripresa su CUDA. Vero.
- LETTO: `trace_resume_updates` entra solo con `a.stage == "benchmark"` e braccio CN/CR (`scripts/contrastive_run.py` 369-373).
  La produzione non registra `rebuilt_bucket_sizes`. Vero.
- LETTO: il protocollo lo dichiara già (riga 16): «La prima applicazione del nuovo codice su CUDA al confine 5.000 rimane
  da osservare» e non afferma l'identità con un continuo fino a 19.618.

## Perché non è «importante»
1. Il meccanismo provato su A100 è lo stesso. LETTO: `prepare_reducer` (`src/wearusfm/training/ddp_resume.py` 40-75)
   ripete `null_backward` del diagnostico (`scripts/diagnostics/contrastive_cn_restart_leg.py` 76-93): deepcopy del runtime,
   backward vero, `zero_grad(set_to_none=True)`, ripristino di buffer e RNG. Aggiunge solo le impronte, la ricevuta e
   un `all_gather_object`. La ricostruzione dei bucket è un fatto interno a DDP. Avviene al primo backward dopo la
   costruzione del wrapper. Non dipende dal passo (544 o 5.000) né dal braccio. Il controllo CPU/Gloo a 4 rank del revisore
   (ESEGUITO da lui) lo conferma anche per C0 e per il checkpoint di fine job.
2. Conseguenza se il riscaldamento non funzionasse su CUDA: si torna alla ripresa ordinaria. Lo scarto osservato allora è
   di un solo aggiornamento, al massimo 1,32% sui primi momenti di Adam (CN) e 0,60% (CR), con CR già PASSED.
   È una perturbazione sotto l'1-1,3% in un passo su 19.618, uguale per costruzione nei tre bracci. Non sposta il confronto
   a pari dose fra C0, CN e CR, che non usa un continuo come termine di paragone. Nessuna regola registrata chiede
   identità con un continuo per i training.
3. Costo e rischio: la ricevuta di neutralità ferma tutti i rank prima dell'update se qualcosa cambia; il checkpoint resta
   intatto (test del candidato, controllo negativo). Un guasto CUDA (memoria del deepcopy, collettiva) farebbe fallire
   presto la continuazione, con spreco di minuti, non di decine di GPU-ore. Non cambia il preventivo.
4. Le vie proposte: (A) costa circa 1 GPU-ora e uno stadio nuovo da adattare; misura la cosa giusta ma non protegge
   da un errore che cambierebbe il risultato. (B1) riguarda i passi 1-576 della fase iniziale, non la ripresa.

## Che cosa resta valido
- Registrare per rank `has_rebuilt_buckets` e `rebuilt_bucket_sizes` dopo il riscaldamento al 5.001 è un'aggiunta economica
  che trasforma la ricevuta da «neutralità» a «efficacia osservata». Conviene, ma non blocca e non richiede una misura GPU
  prima del lancio. Basta dichiarare nel protocollo che l'efficacia sarà letta a posteriori e che un esito negativo
  si registra senza fermare la catena.

## Non verificato
- Nulla su CUDA/NCCL. Non ho rieseguito l'esperimento Gloo del revisore (ne ho letto l'esito nel rapporto).
