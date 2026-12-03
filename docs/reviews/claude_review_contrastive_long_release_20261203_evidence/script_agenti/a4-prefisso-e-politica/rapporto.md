# Revisore a4 — premesse numeriche (neutralita' a politica spenta, prefisso O-B)

Commit esaminato d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545 (clone in sola lettura); storico e05c0582.

## (A) tests/cpu/test_contrastive_long_policy_off.py

Eseguito: 1 rank `1 passed in 45.89s`; `WEARUSFM_EQUIVALENCE_RANKS=2` `1 passed in 38.29s` (log testA_r1.log, testA_r2.log).

Che cosa confronta: due sottoprocessi (src storico da `git archive e05c058 src`, src della release), stesso fixture
`_pose_setup` (3 sessioni capgmyo/emg2pose/ninapro_db2), config `_config` di test_contrastive_runtime (modello small, batch 4,
WSD total 4, max_steps 4, fill_steps 0, ramp_steps 1, keep_checkpoints=(2,)). Sequenza: calibrazione CN, C0, CN, CR fino a 4 passi,
poi per C0/CN/CR una ripresa da checkpoint_step0000002.pt fino a 4. Confronto: insieme dei file uguale; .pt tensore per tensore con
torch.equal (`_same_nested`), .jsonl e .json uguali dopo aver tolto solo i tempi, altri file byte per byte.
Tutto con contrastive_resume_warmup=False (default) in ENTRAMBI: confronta solo il percorso a politica spenta.

Che cosa NON copre: (i) il percorso di produzione con contrastive_resume_warmup=True (preparatorio e record_layout non eseguiti);
(ii) fill/rampa realistiche (fill 0, rampa 1, 4 passi); (iii) prefetch, num_workers>0, CUDA/NCCL, bf16; (iv) osservatore C0
(contrastive_target_parity.observe_control, richiede CUDA) e tracciatore CN/CR dei benchmark; (v) dosi diverse (max_steps uguale
nei due lati). Con 1 rank il ramo `use_terms` passa comunque (contrastive is not None), con 2 rank c'e' DDP Gloo.

## (C) Usi di cfg.max_steps e schedule.keep_checkpoints dentro train() (src/wearusfm/training/run.py, d58b12f)

- run.py:1617 `while step < cfg.max_steps` — solo la fine del ciclo.
- run.py:1792 `if step % cfg.eval_every == 0 or step == cfg.max_steps` — diagnostiche sul processo 0 DOPO l'aggiornamento
  `step` (e dopo il calcolo dei campi di gradiente del record): nel benchmark (576) scatta a 576, cioe' dopo l'ultimo
  aggiornamento confrontato da O-B; aggiunge al record solo campi di collasso, non in FIELDS. Nessun effetto sul prefisso 1..576.
- run.py:1661-1669 (nuovo) record_layout quando `restart_step is None and step+1 in keep_checkpoints` — con keep [5000, 19618]
  la prima osservazione e' prima dell'aggiornamento 5000, fuori dal prefisso. Legge `reducer._get_zeros_like_grad_buckets()`
  (buffer di zeri, nessun RNG) e fa un all_gather_object.
- run.py:1822-1826 checkpoint con nome se `step in keep_checkpoints` -> save() (run.py:1596-1612): torch.get_rng_state e
  all_gather_object/barrier, nessun nuovo estratto RNG; nel benchmark c'e' a 544, in produzione no.
- Lo schedule (LR) dipende da total_steps (run.py:878-887 `_lr_at`), NON da max_steps: total_steps 49046 in benchmark e produzione
  (cohort config), quindi stessa LR a ogni passo. Rampa contrastiva: contrastive_objectives.py:103 dipende solo da fill/ramp.
  Campi di gradiente globali: contrastive_objectives.py:110-111 (grad_every, grad_steps, grad_dense_*), uguali nelle due ricette.
- Nessun uso di max_steps/total_steps/keep_checkpoints in src/wearusfm fuori da run.py che entri nel training
  (`grep -rn` -> solo harness/spectral_ab.py, lettore). In train() gli unici usi di cfg.max_steps sono 1617 e 1792.
- La ricetta di produzione e' la config del benchmark con soli max_steps e keep_checkpoints cambiati
  (scripts/release/contrastive_long_evidence.py:88-96, hash firmati in plan.json).

Conclusione (C): nel codice nessun uso di max_steps o keep_checkpoints cambia stato numerico, RNG o ordine dei dati prima
dell'aggiornamento 576; le differenze (valutazione a 576, salvataggio a 544, layout a 5000) stanno dopo o fuori dal prefisso.

## Conteggio O-B sui benchmark pubblicati
Letti results/.../benchmark_execution_20261121/{C0,CN,CR}/metrics.jsonl: 576 righe ciascuno, 2086 valori dei FIELDS per braccio
(grad_norm/grad_clip_factor/contrast_projector_grad_norm 576 ciascuno, i cinque contrast_global_* 71 ciascuno, shared_grad_* 1
ciascuno), tutti float finiti. Il "2.086 confronti per braccio" del protocollo e' corretto.

## (B) Prefisso dei campi di gradiente su CPU (2 rank Gloo, torch 2.14)
Script: prefix_exp.py e run_all.sh in questa cartella. Fixture `_pose_setup`, config `_config` (small) con WSD total 40
(decay_start 32, analogo di 49046), warmup 2, fill 2 + rampa 3 (pesi CN 0, 0, .033, .067, .1 ...), grad_every 4, grad_steps (6,),
dense 5..7, pose_grad_every 5, eval_every 1000. Bracci C0 e CN (CR non provato per tempo).
Esecuzioni: H8k4 = codice storico e05c058, max 8, keep (4,) (+ tracciatore storico trace_resume_updates 4..8 per CN, analogo
benchmark); H24 = storico, max 24, keep (); R8 = release, warmup=True, max 8, keep (24,32) (analogo produzione 5000/19618);
R24 = release, warmup=True, max 24, keep (24,32) (layout registrato a 24); R24k4 = release, warmup=True, keep (4,24,32).
Esito (struct.pack bit a bit sui FIELDS di contrastive_long_readout.py):
- B1 dose: R8 vs R24, 8 passi, 52 valori, nessuna differenza (C0 e CN).
- B2 salvataggio intermedio: R24 vs R24k4, 24 passi, 129 valori, nessuna differenza; H8k4 vs H24, 8 passi, 52 valori, nessuna (C0 e CN).
  Il salvataggio + record_layout a 4 non cambia i passi 5..24.
- B3 storico vs release con politica attiva: H8k4 vs R8 e H8k4 vs R24 (8 passi, 52 valori), H24 vs R24 (24 passi, 129 valori,
  compreso il passo 24 col record_layout): nessuna differenza, C0 e CN.
- Checkpoint finali H24 vs R24: tutte le chiavi uguali (torch.equal) tranne `config` (keep) e `ddp_resume_policy` (marcatore
  nuovo); R24 vs R24k4: solo `config`. Summary R24: {'policy': 'neutral_backward_v1', 'checkpoint_step': None, 'applied_before_update': None}.
Totale valori confrontati: 2 x (52+129+52+52+52+129) = 932, zero differenze.

Nessun rilievo bloccante dalla mia area. Nota operativa: un mio primo tentativo e' stato invalidato da due cicli concorrenti
(processi uccisi e cartella rifatta); i numeri sopra sono del solo ciclo pulito.
