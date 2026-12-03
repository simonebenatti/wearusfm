# Revisore a3 — riduttore DDP (O-A) e backward preparatorio, commit d58b12f0

Esito: nessun rilievo bloccante. Due osservazioni (copertura dei test e formulazione del documento).

## Verificato
1. Eccezioni di record_layout (ddp_layout.py:72-95): tutte quelle plausibili nel try sono sottoclassi delle sei catturate
   (KeyError mappa id; ValueError zip strict/indici/inventario/JSONDecodeError/UnicodeDecodeError; OSError open("x")/read/gethostname;
   TypeError json/record malformato; RuntimeError anche per torch.cuda.OutOfMemoryError e DistBackendError). Fuori dal try restano solo
   all_gather_object (collettivo: se fallisce, fallisce ovunque) e StopIteration di next(student.parameters()), impossibile.
   Un'eccezione non catturata su un rank: il trainer gira sotto `torch.distributed.run --standalone --nproc_per_node=4`
   (contrastive_long_jobs.py:309-310), l'agente elastico abbatte gli altri worker (max_restarts 0), nessuna attesa fino al limite SLURM.
   Prova a 2 processi Gloo (failure_probe.py): ricevuta 5001 preesistente su rank 1, ricevuta 5000 alterata ma con hash coerente,
   ricevuta 5000 mancante: entrambi i rank restituiscono lo stesso verdetto, senza blocchi; caso sano: [None, None].
   In run.py:1661-1669 il verdetto comune porta tutti i rank al break prima di opt.step, senza save() (run.py:1838) e con STOP.
2. _get_zeros_like_grad_buckets: torch la usa solo in join (_DDPJoinHook, distributed.py:1974 su 2.14; 1595 su 2.2 a Leonardo).
   Restituisce zeros_like dei buffer e i parametri dei gruppi; effetti: un'allocazione temporanea pari ai gradienti (~120 MB su 30M fp32)
   e il riempimento della cache dei parametri per gruppo, gia' riempita dalla riduzione vera dopo la ricostruzione. Prova
   (bitwise_probe.py, 2 Gloo, AdamW, dropout, 6 passi, gruppo misto fp32/fp64): gradienti, pesi e RNG identici bit a bit con e senza
   lettura su entrambi i rank; layout del passo 0 (costruzione, 2 gruppi) diverso dal passo 1 (ricostruito, 3 gruppi), stabile 1..5.
3. Mappa id: DDP avvolge _Objective(student) (run.py:437, 513-520); i tensori sono gli stessi di student.named_parameters().
   attach_contrastive_head(student) (run.py:1394-1396) avviene prima di _ddp_wrap (run.py:1475) per tutti i bracci, C0 compreso:
   proiettore = ultimi parametri (266-269). find_unused_parameters=False (rvq_codes None, keep_readout False nei tre config di benchmark),
   quindi DDP ricostruisce i gruppi; le tracce storiche CN/CR hanno 32 righe (545..576) con un solo layout ricostruito, 7 gruppi,
   270 parametri distinti. index_probe.py: gli id di bucket_layout coincidono con rebuilt_per_bucket_param_indices e i byte con
   rebuilt_bucket_sizes del logger DDP, con modulo avvolgente, parametro congelato e gruppo fp64.
4. Momento della lettura: nella continuazione il preparatorio (prima backward del processo, gruppi di costruzione) registra l'ordine;
   il forward vero del 5001 ricostruisce; la lettura dopo la backward vera vede il layout ricostruito. In un run continuo i gruppi si
   ricostruiscono una sola volta (passo 2) e restano quelli fino a 19.618: il layout al 5.000 della prima fase e' quello che un continuo
   userebbe al 5.001. Il confronto e' quello giusto. Trigger: fase iniziale solo a step+1=5000 (keep_checkpoints [5000,19618],
   max_steps 5000); continuazione solo a warmed_update=5001; stessa cartella runs/ARM (contrastive_long_jobs.py:281), file 5000 presenti
   e pinnati da first_phase_pins.
5. Test: `pytest tests/cpu/test_contrastive_training_layout.py tests/cpu/test_contrastive_training_warmup.py`: 21 passed in 33,75 s
   (35 s totali). Dimostrano: lettura nativa = hook reale su modello misto, prima e dopo la ricostruzione (prefetch spento);
   tre bracci a 4 rank con prefetch spento e acceso: ricevute senza errori, layout 3 (resume) = layout 2 (initial), traiettoria uguale.
   Doppia causa: provata solo a un processo con all_gather_object sostituito (test_neutral_backward_reports_all_failure_reasons).
6. Diff di ddp_resume.py: senza errori failure = " | ".join([]) or None = None, come prima; la ricevuta ha in piu'
   backward_failure=None e boundary_failure=None. Cambia solo il testo con errori (cause concatenate invece di sovrascritte).

## Osservazioni
- O1: il percorso di errore di record_layout dentro il trainer e il preparatorio che fallisce su un solo rank non hanno un test
  multi-processo nel commit (grep: nessun test chiama record_layout ne' prova "DDP layout observation failed"). Le mie prove a 2 rank
  coprono record_layout, non il break del trainer.
- O2: il documento dice che il confronto storico "e' verificato anche alla chiusura del job": nel trainer al 5.000 si confrontano solo
  i rank; il confronto con le tracce storiche e' solo nel lettore di chiusura (verify_layout). Uno scarto storico non ferma
  l'aggiornamento 5.000, chiude la cella come FAILED_REQUIRES_REVIEW con il checkpoint salvato.
- Nota di progetto: alla fase iniziale l'arresto prima dell'aggiornamento 5.000 non protegge nulla (i 4.999 aggiornamenti precedenti
  hanno usato lo stesso layout) e costerebbe la fase; nessun innesco realistico trovato (i gruppi sono sincronizzati dal rank 0 in
  rebuild_buckets; le cause residue sono errori di scrittura su SCRATCH che colpirebbero anche il checkpoint).

## Non verificato
- Uguaglianza su CUDA/NCCL, torch 2.2, dell'ordine di prontezza dei gradienti fra passo 1 (coda vuota) e preparatorio al 5.001 per C0 e CR.
- Sorgente C++ del riduttore 2.2 (get_grad_buckets, sync_bucket_indices): letto solo il lato Python e lo stub.
