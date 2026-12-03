# a2-falsi-allarmi

## Sintesi
Area A2 (falsi allarmi a fine fase) sul commit d58b12f0. Ho controllato ogni campo letto da verify_phase, verify_layout, warm_receipts, checked_checkpoint e first_phase_pins. Su un run sano i valori scritti dal trainer coincidono con quelli attesi, sia nella fase 1-5.000 sia nella continuazione 5.001-19.618. Nessun rilievo bloccante. Tre osservazioni: file scientifici che restano solo su SCRATCH, alcuni controlli deboli nella fase 2 e il margine di 300 s non misurato. Rapporto: /private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rel_agents/a2-falsi-allarmi/rapporto.md

## Verificato
- a. summary.json: stopped='max_steps' (run.py:1587). steps=step, cioè il totale ripristinato dal checkpoint. world_size=4 e batch_per_process=32/4=8 (run.py:1856-1861); workers_per_rank=6 (contrastive_run.py:397). contrastive_resume_warmup vale (None, None) nella fase 1 e (5000, 5001) nella fase 2 (run.py:1615, 1653, 1862-1864). optimizer_updates=step conta il totale, non i soli passi del processo (run.py:1875). provenance.source_sha256 è source_digest() del checkout congelato.
- b. config.json viene riscritto dal rank 0 a ogni avvio, quindi nella fase 2 contiene max_steps 19618. Ho rigenerato le sei ricette con prepare_recipes.py: gli SHA coincidono con plan.json. Dopo config_from_dict→config_to_dict→JSON, la forma canonica è uguale a quella della config del benchmark con max_steps sostituito e keep_checkpoints=[5000,19618]: True per C0, CN e CR in entrambe le fasi. config_canonical_sha256 del profilo numerico coincide con lo SHA calcolato dal lettore.
- c. I profili numerici si chiamano numeric_profile.rank{r}.json nella fase 1 e numeric_profile.resume19618.rank{r}.json nella fase 2 (contrastive_run.py:270-273). phase = release.phase. assert_numeric_flags passa su tutti i 12 profili storici dei benchmark.
- d. O-B: confronto di ciascun metrics.jsonl storico con se stesso, 2.086 valori per braccio. Per campo: grad_norm, grad_clip_factor e contrast_projector_grad_norm 576 ciascuno; i cinque contrast_global_* 71 ciascuno; i tre shared_grad_* 1 ciascuno. 576 righe, passi 1..576. I campi dipendono solo dalla ricetta (contrastive_objectives.py:110; pose_grad_every 500), identica al benchmark. metrics.jsonl ha una riga per passo, aperto in append (run.py:1556, 1813). Il LR non dipende da max_steps (run.py:878). Il passo extra di valutazione a 576 e il salvataggio a 544 nel benchmark non toccano i campi né l'RNG. Il tracciatore CN/CR si limita a osservare. L'osservatore C0 ripristina RNG e stato, e i tre benchmark coincidono 256/256 su norma e clipping anche dopo l'osservazione a 128.
- e. O-A: i quattro SHA storici coincidono per CN e CR, e il formato della prima riga è quello letto dal codice. Ho costruito lo studente su CPU con attach_contrastive_head: 270 parametri con requires_grad in C0, CN e CR, per 28.559.133 elementi, pari a summary.parameters. L'ordine di named_parameters coincide con quello dei parametri di DDP su _Objective(student). I 7 gruppi storici coprono gli indici 0..269 e i byte coincidono gruppo per gruppo; il sesto gruppo è float64 (8.560 elementi = 68.480 byte), caso ammesso da _check_production_layout. Le letture del 03/12 confermano che torch 2.2 su Leonardo espone _get_zeros_like_grad_buckets e i metodi di GradBucket.
- f. O-C: le 14 chiavi di BOUNDARY coincidono con quelle scritte da ddp_resume._boundary (8 componenti, 4 RNG, input_sha256, grad_none). Il nome del file usa step0005001 (update = runtime.step+1). I tipi di schema, arm, rank, world_size, update e failure sono coerenti; backward_failure e boundary_failure valgono None se non ci sono errori.
- g. checked_checkpoint: i campi letti esistono e hanno i valori attesi. rank_rng e world_size vengono da save (run.py:1596-1606); ddp_resume_policy dal payload (1493); queue.last_step = endpoint-1 (contrastive_objectives.py:187). Provenance e initial_sha sono coerenti con validate_training. first_phase_pins legge i pin in cell_files, prima della ripresa: le riscritture successive di config, summary, metrics e checkpoint non rompono alcun controllo.
- h. preserve: nessuna collisione fra i nomi dei file del run e quelli della cartella di controllo; un file mancante produce FAILED_REQUIRES_REVIEW; la ricevuta d'archivio viene scritta per ultima e coincide byte per byte con quella di controllo.
- Test: tests/cpu/test_contrastive_long_readout.py e test_contrastive_long_jobs.py, 26 superati.

## Rilievi
### A2-1 [non_bloccante] Parte dei file scientifici resta solo su SCRATCH
Affermazione: preserve archivia su WORK solo checkpoint.pt, summary.json, config.json, metrics.jsonl, ddp_*.json, numeric_profile*.json e i JSON di controllo. Restano fuori pose_panel.jsonl, fixed_eval.jsonl, pose_provenance.json, origin_sessions.json, fixed_eval_set.json, pose_panel_set.json e checkpoint_step0005000.pt.
Prova: contrastive_long_jobs.py, preserve: names = 4 file fissi + glob ddp_*.json e numeric_profile*.json; i file elencati sono scritti dal trainer (vedi il contenuto di benchmark_execution_20261121/CN).
Riproduzione: Leggere preserve() e confrontare con ls results/infra/contrastive_targets_20261118/benchmark_execution_20261121/CN.
Conseguenza: I pannelli di posa e le valutazioni fisse ogni 500 passi vengono cancellati da SCRATCH dopo 40 giorni. Nessuna GPU-ora persa.
Rimedio: L'operatore li copia su WORK, oppure li include nella raccolta.

### A2-2 [osservazione] Controlli deboli nella fase 2 e su C0
Affermazione: Per C0, O-A non ha un riferimento storico ('not_recorded'). verify_phase a 19.618 non controlla la continuità di metrics.jsonl (19.618 righe, prefisso 1-5.000 invariato) né il legame fra checkpoint e summary.final_student_sha256.
Prova: ddp_layout.py verify_layout (arm != 'C0'); contrastive_long_readout.py verify_phase, ramo else: solo warm_receipts.
Riproduzione: None
Conseguenza: Un metrics.jsonl troncato o alterato nella fase 2 passerebbe i controlli.
Rimedio: Controllo dell'operatore in fase di raccolta.

### A2-3 [osservazione] Margine di 300 s non misurato
Affermazione: time_limit_s = walltime - 300 si misura dall'ingresso in train(). Il margine deve coprire: avvio del controller, scontrol, cell_files (nella fase 2 anche l'hash di checkpoint e la rilettura O-A/O-B dell'archivio), la validazione --validate-only e quella dei quattro rank, poi verify_phase, torch.load del checkpoint e copia con doppio hash su WORK (checkpoint di 463.190.144 byte secondo le letture).
Prova: contrastive_long_jobs.py execute e cell_files; run.py:1243 t_start; letture_20261203, dimensione dei checkpoint.
Riproduzione: None
Conseguenza: Bassa probabilità, dato che il preventivo richiede circa il 50% oltre la proiezione: se il trainer arriva al limite, la cella si chiude con 'limite di tempo'.
Rimedio: Nessuno nel codice; registrare i tempi della prima cella.

## Non verificato
- Che i primi 576 aggiornamenti siano identici bit a bit su GPU con il nuovo sorgente rispetto al codice storico: è la premessa di O-B. Si appoggia al test di neutralità su CPU, che non ho rieseguito.
- Che su NCCL e A100 il reducer, dopo il backward preparatorio a 5.001, ricostruisca gli stessi gruppi del passo 5.000 (record_layout fallirebbe al primo aggiornamento, con poca spesa).
- Il formato reale di scontrol in checked_allocation (NumCPUs, AllocTRES, QOS): un rifiuto all'avvio consumerebbe l'ID monouso. È fuori dalla mia area e servirebbe una lettura su Leonardo.
- Il contenuto reale del rapporto 'phase_receipt' e il comportamento con una quota WORK vicina al limite (993G su 1T il 03/12).

Rapporto: None
