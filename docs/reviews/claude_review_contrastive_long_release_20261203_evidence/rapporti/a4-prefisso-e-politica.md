# a4-prefisso-e-politica

## Sintesi
Nella mia area non c'è niente che blocchi il lancio. Su CPU, con 2 rank Gloo, il prefisso dei campi di gradiente coincide bit a bit in tutte le tre prove (B1, B2, B3), sia per C0 sia per CN: 932 valori confrontati, nessuna differenza. Le tre prove confrontano due dosi diverse, un run con e uno senza salvataggio e layout a un passo intermedio, e il trainer storico e05c058 con quello della release a politica attiva. Nel codice nessun uso di max_steps o di keep_checkpoints cambia lo stato numerico, l'RNG o l'ordine dei dati prima dell'aggiornamento 576. Il test della neutralità a politica spenta passa con 1 e con 2 rank, ma copre solo il percorso con contrastive_resume_warmup=False. Il conteggio di O-B (2.086 valori per braccio) torna con i benchmark pubblicati. Non ho provato CR, l'osservatore C0 (gira solo su CUDA) né il comportamento su GPU. Rapporto: /private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rel_agents/a4-prefisso-e-politica/rapporto.md

## Verificato
- (A) tests/cpu/test_contrastive_long_policy_off.py passa con 1 rank ('1 passed in 45.89s') e con WEARUSFM_EQUIVALENCE_RANKS=2 ('1 passed in 38.29s'). Usa il sorgente storico estratto con git archive da e05c058 e quello della release sullo stesso fixture _pose_setup. Esegue la calibrazione CN e C0, CN, CR fino a 4 passi (fill 0, rampa 1, WSD total 4, keep (2,)), più una ripresa da checkpoint_step0000002 per ogni braccio. Confronta: insieme dei file, .pt tensore per tensore con torch.equal, .jsonl e .json dopo aver tolto solo i campi di tempo, il resto byte per byte. Entrambi i lati girano con contrastive_resume_warmup=False.
- (A) Il test NON copre: la politica attiva (né il preparatorio né record_layout vengono eseguiti); fill e rampa realistiche; prefetch e num_workers>0; CUDA, NCCL e bf16; l'osservatore C0 e il tracciatore CN/CR dei benchmark; dosi diverse fra i due lati.
- (B1) Due dosi con lo stesso codice della release e politica attiva: R8 contro R24 (keep (24,32), WSD total 40, fill 2 + rampa 3). 8 passi, 52 valori, zero differenze, per C0 e per CN.
- (B2) Salvataggio intermedio: R24 contro R24k4, cioè keep (4,24,32), che con politica attiva aggiunge anche record_layout a 4. 24 passi, 129 valori, zero differenze. Sul codice storico, H8k4 (keep 4) contro H24: 8 passi, 52 valori, zero differenze. Vale per C0 e per CN.
- (B3) Storico contro release con politica attiva nella fase iniziale. H8k4 (storico, keep 4, tracciatore trace_resume_updates 4..8 per CN, analogo al benchmark) contro R8 e contro R24: 52 valori ciascuno. H24 contro R24: 129 valori, compreso il passo 24 con record_layout. Zero differenze per C0 e per CN.
- Checkpoint finali: H24 e R24 sono identici con torch.equal su tutte le chiavi tranne config (keep) e ddp_resume_policy; R24 e R24k4 differiscono solo in config. Il summary di R24 riporta policy neutral_backward_v1, checkpoint_step None, applied_before_update None.
- (C) In train() cfg.max_steps compare solo in run.py:1617 (condizione del ciclo) e run.py:1792 (valutazione a step==max_steps, sul processo 0, dopo l'aggiornamento e il calcolo dei campi di gradiente; aggiunge solo campi di collasso, che non sono fra quelli di O-B).
- (C) keep_checkpoints compare in run.py:1661-1669 (record_layout prima dell'aggiornamento 5000: legge _get_zeros_like_grad_buckets e fa un all_gather_object, nessun RNG) e in run.py:1822-1826 (checkpoint con nome tramite save() a run.py:1596-1612: get_rng_state, all_gather_object e barrier, nessun nuovo estratto).
- (C) La LR dipende da total_steps (_lr_at, run.py:878-887), che vale 49046 sia nel benchmark sia in produzione. La rampa contrastiva dipende solo da fill e ramp (contrastive_objectives.py:103). I campi di gradiente globali dipendono da grad_every, grad_steps e grad_dense (contrastive_objectives.py:110-111), uguali nelle due ricette. In src/wearusfm max_steps, total_steps e keep_checkpoints non compaiono in nessun altro punto del training (fuori da run.py solo in harness/spectral_ab.py, che legge i risultati).
- La ricetta di produzione è la config del benchmark con i soli max_steps e keep_checkpoints cambiati (contrastive_long_evidence.py:88-96; hash in plan.json).
- Conteggio di O-B: in results/.../benchmark_execution_20261121/{C0,CN,CR}/metrics.jsonl ci sono 576 righe e 2.086 valori dei FIELDS per braccio (576+576+576 per i tre campi presenti a ogni passo, 5x71 per i campi globali, 3x1 per shared_grad), tutti float finiti. Il numero del protocollo è corretto.
- Osservatore C0 storico (contrastive_target_parity._measure_case e measure, lettura del codice): costruisce un modello e un reducer DDP nuovi, ripristina l'RNG e controlla live_state_restored su stato, coda, copertura, RNG e gradienti. Non tocca il reducer vivo.

## Rilievi
### a4-oss-1 [osservazione] Il test di neutralità copre solo la politica spenta
Affermazione: test_contrastive_long_policy_off.py prova la neutralità del codice della release solo con contrastive_resume_warmup=False. I sei job di produzione girano invece con la politica attiva (contrastive_run.py: contrastive_resume_warmup=(a.stage == 'training')). L'equivalenza del percorso attivo nella fase iniziale non è nel test.
Prova: tests/cpu/test_contrastive_long_policy_off.py:38-49: nessun argomento contrastive_resume_warmup passato a trainer.train. scripts/contrastive_run.py:398.
Riproduzione: Leggere il test; per la copertura del percorso attivo, eseguire run_all.sh nella cartella a4-prefisso-e-politica.
Conseguenza: Nessuna perdita: le mie prove B3 (932 valori, zero differenze) coprono il percorso attivo della fase iniziale per C0 e CN. Resta una lacuna di copertura del test versionato.
Rimedio: Facoltativo, al prossimo giro: aggiungere al test una variante a 2 rank con politica attiva e keep su un passo intermedio, come R24k4 nel mio prefix_exp.py.

## Non verificato
- Braccio CR: le prove B1-B3 sono state eseguite solo per C0 e CN, per mancanza di tempo.
- Comportamento su GPU (CUDA/NCCL, bf16, prefetch con num_workers=6, nodi diversi): la riproducibilità bit a bit dei campi di gradiente fra job separati si basa sulle evidenze storiche (benchmark coincidenti 256 su 256 fra i bracci, repliche A/B), non su una misura mia.
- Osservatore C0 a peso zero a 128 e 256 nel benchmark: gira solo su CUDA e non l'ho eseguito su CPU. Leggendo il codice, ripristina RNG e stato e usa un DDP separato, quindi O-B non dovrebbe vedere differenze fra 257 e 576. Non c'è però una prova empirica oltre a quella fra 129 e 256 (C0 coincide con CN e CR).
- Ripresa con preparatorio (fase 5.001-19.618) e O-A/O-C: fuori dalla mia area, non provati.
- Effetto della valutazione e del checkpoint al passo 576 del benchmark sullo stato successivo: irrilevante per O-B, che si ferma a 576, e non misurato.

Rapporto: /private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rel_agents/a4-prefisso-e-politica/rapporto.md
