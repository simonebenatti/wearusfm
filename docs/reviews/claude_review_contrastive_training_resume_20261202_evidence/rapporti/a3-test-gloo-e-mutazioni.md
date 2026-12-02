# A3 — Regressioni, test Gloo a quattro processi e mutazioni

Candidato `4bef3160`, base `d7f62939`. Cartella di lavoro:
`/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume/agents/a3-test-gloo-e-mutazioni/`
(script `variante_gloo.py`, `mutazioni.py`, `iniezione_confine.py`; log `wide.log`, `v_default.log`, `v_small.log`, `v_prefetch.log`, `mutazioni.log`, `mutazioni.json`).
Nessun comando di rete, nessun submit, nessuna scrittura nel clone (git status del clone pulito, HEAD = 4bef3160).

## 1. Regressioni (ESEGUITO)

- Tre file indicati da GPT (`test_contrastive_training_warmup.py`, `test_contrastive_run.py`, `test_cn_restart_package.py`):
  **35 passed in 20.60s**.
- Selezione «504 test distinti»: il protocollo (`docs/contrastive_training_resume_20261202.md`, riga 18) dà solo il numero.
  Né il protocollo, né il registro (`docs/claude_GPT_shared`), né `docs/decisioni.md`, né `training_proposal_20261202/` elencano file o comando.
  Ho eseguito tutti i `tests/cpu/test_contrastive_*.py` (443 test), `tests/cpu/test_cn_restart_*.py` (74) e i test DDP
  `test_ddp_equivalence.py`, `test_ddp_equivalence_script.py`, `test_training_ddp.py`, `test_pose_panel_ddp.py` (25):
  **542 passed in 334.54s**, nessun fallimento, nessuno skip.
- Il numero 504 **non è riproducibile in modo univoco**. Una combinazione che lo dà è 443 contrastivi + `test_cn_restart_observe` (30)
  + `test_cn_restart_compare` (18) + `test_cn_restart_package` (13) = 504, ma esclude proprio i test DDP che la frase cita. È una mia deduzione aritmetica, non una fonte.

## 2. Potere discriminante del test Gloo (ESEGUITO)

`variante_gloo.py` riproduce lo scenario del test del candidato (stessa `_config`, `muscle_dropout=.25`, `keep_checkpoints=(2,3)`, fork a 2, quattro rank Gloo)
e confronta gli stessi `SCIENTIFIC_CHECKPOINT` del continuo e della ripresa, con politica SPENTA (continuo e ripresa a `contrastive_resume_warmup=False`) e ACCESA.

Bucket cap di default (25 MiB; `_get_ddp_logging_data()` sul rank 0):
- DDP iniziale: 2 gruppi, `bucket_sizes = 82140, 27008` byte. Dopo la ricostruzione: 2 gruppi, `27008, 82140`, con ordine e composizione diversi.
- Ripresa a politica spenta: backward contati 2, `has_rebuilt_buckets = 0` a fine run (la riduzione del primo update usa i gruppi di costruzione).
- Ripresa a politica accesa: backward 3, `rebuilt_bucket_sizes = 27008, 82140` come nel continuo.

| Braccio | Politica | Tensori scientifici diversi a 3 | a 4 (finale) | Metriche diverse oltre ai tempi |
|---|---|---:|---:|---|
| C0 | spenta | 216 | 263 | grad_norm e grad_clip_factor a 3; a 4 anche total, log_rms, band_shape, log_env |
| CN | spenta | 243 | 285 | a 3 anche contrast_projector_grad_norm; a 4 contrast_nce |
| CR | spenta | 229 | 270 | a 4 contrast_nce, jepa, total |
| C0, CN, CR | accesa | 0 | 0 | nessuna (solo t_data_s, t_step_s, t_data_s_mean) |

A 3 le differenze stanno in student (26-35 tensori), teacher (14-18), `exp_avg` (84-96) e `exp_avg_sq` (90-96). Ordine di grandezza: fino a ~1e-14 assoluto al primo update, ~1e-10 a 4.
Con `bucket_cap_mb=0.02`: 2 gruppi iniziali, 5 ricostruiti (analogo del 2→7 su NCCL). Spenta: 265/281, 211/287, 200/269 tensori diversi; accesa: 0 ovunque.
Con `prefetch=True` e `grad_checkpoint=True` (come nelle ricette di produzione, assenti nel test): stessi conteggi, accesa sempre 0.

**Conclusione:** su Gloo la ripresa ordinaria NON coincide con il continuo; il test del candidato prova quindi **efficacia e neutralità**, non solo la neutralità.
Il meccanismo su Gloo è un cambio di composizione dei gruppi (2→2), non di numero come su NCCL (2→7).

## 3. Che cosa il test confronta (LETTO + ESEGUITO)

- `SCIENTIFIC_CHECKPOINT` (14 chiavi): student, teacher, optimizer, step, alarm_counts, stream, data_signature, contrastive_state,
  contrastive_initial_sha256, contrastive_provenance, world_size, rank_rng, torch_rng, pose_stats_sha256.
  Esclude soltanto `config`, `cuda_rng` (None su CPU) e il marcatore `ddp_resume_policy`. Verificato sui checkpoint reali: l'insieme delle chiavi è questo.
- Metriche: 9 chiavi (windows, total, grad_norm, pose, contrast_nce, contrast_rnc, i due pesi, contrast_projector_grad_norm). La mia variante confronta
  tutte le chiavi: con la politica accesa diverge solo il tempo.
- Conteggio dei backward: hook sul parametro foglia `anchor_heads.rms.bias`, presente in tutti i bracci. Nel test `accum_steps=1` e un micro-batch per rank,
  quindi 1 chiamata per backward: continuo 4, ripresa 3. È un contatore adeguato qui; con accumulo conterebbe i micro-batch.
- Controllo negativo: copre solo la ricevuta già esistente sul rank 2 (apertura `x` fallisce, raccolta fra rank, stop di tutti, byte del checkpoint invariati, metriche vuote).
  NON copre: il confronto prima/dopo del confine, il fallimento del backward preparatorio, la guardia della politica alla ripresa in `run.py`.

## 4. Mutazioni (ESEGUITO)

49 mutazioni su `ddp_resume.py` (23), `run.py` (11), `contrastive_run.py` (15). Su ciascuna eseguiti `test_contrastive_training_warmup.py` e `test_contrastive_run.py`
(il terzo file non importa il codice mutato). Baseline nell'albero estratto: 22 passed. **Uccise 28, sopravvissute 21.**

Uccise (rilevanti): nessun ripristino RNG torch CPU (D03), nessun deepcopy (D05), nessun zero_grad (D06/D07), raccolta fra rank saltata (D16, per stallo e timeout a 99 s),
apertura `w` (D17), errore della ricevuta ignorato (D18), nome della ricevuta senza passo (D19), passo sbagliato (D20), backward saltato (D21),
mai/sempre/anche all'avvio (R01-R03), runtime vivo invece della copia (R04), fallimento ignorato (R05), marcatore assente (R08), restart_step nullo (R11),
controlli della continuazione su politica nel checkpoint, riepilogo, braccio nel checkpoint e nella coda, provenienza, blocco training (C04, C05, C07-C11, C15), nomi dei profili (C12, C13).

Sopravvissute:
- **Confine non verificato dai test:** D09 (confronto prima/dopo tolto), D10, D11 (ottimizzatore omesso), D12 (stato contrastivo omesso), D13 (RNG omessi), D14 (buffer omessi), D15.
- D22 (fallimento del backward preparatorio ignorato).
- D01, D02 (RNG Python e NumPy non ripristinati), D08 (buffer non ripristinati): nel modello piccolo il passaggio non li consuma o non li cambia.
- D04 (RNG CUDA non ripristinato): non esercitabile su CPU.
- D23 (braccio sbagliato nella ricevuta).
- R07 (guardia della politica alla ripresa in `run.py` tolta), R09 (grad_diag), R10 (guardia «solo distribuito»).
- C01, C02 (`validate_release` non controlla la politica), C03, C06 (ridondanti con altri controlli), C14 (`main()` non attiva mai il riscaldamento).

Prova compensativa (ESEGUITO, `iniezione_confine.py`, un processo Gloo, oggetti stub): il controllo del confine in produzione rileva
parametro modificato, stato di Adam, coda e scratch del runtime vivo, input e bersagli modificati (7 su 7 → «changed the scientific boundary»);
estrazioni RNG Python, NumPy e Torch durante il passaggio vengono ripristinate (nessun errore). Quindi il codice funziona, ma nessun test del candidato lo blocca.

## 5. Che cosa prova ciascuna evidenza

(a) Test CPU/Gloo del candidato: codice di produzione (`run.train` e `ddp_resume.prepare_reducer`), tre bracci, quattro rank, modello piccolo (~27k parametri),
fork a 2, due update dopo la ripresa. Mostra uguaglianza bit per bit con il continuo a 3 e 4. La mia variante mostra che senza il passaggio non c'è uguaglianza.
(b) Misura NCCL del 27/11: codice del diagnostico (`scripts/diagnostics/contrastive_cn_restart_leg.py`), solo CN, fork 544, update 545-576, quattro A100.
`report.json`: `status SUPPORTED`; nella gamba warm i tensori a 576 coincidono; differiscono solo `cuda_rng.1-3`.
(c) Nessuna delle due prova: il codice di produzione su CUDA/NCCL con bf16; il fork a 5.000 con le ricette reali (prefetch, grad_checkpoint, muscle_dropout 0,4);
C0 e CR su CUDA; il ripristino dell'RNG CUDA (mutazione D04 invisibile su CPU; lo rileverebbe solo la ricevuta sul cluster, fermando il job);
l'identità con un continuo fino a 19.618 (il protocollo lo ammette: riga 16).

## Nota di igiene

Il clone ha 9 cartelle `__pycache__` ignorate da git (status pulito). Le date (17:50 e 18:08) non coincidono con i miei comandi, ma un mio comando di analisi (~17:59) non aveva
`PYTHONDONTWRITEBYTECODE`: posso aver aggiunto file `.pyc` a cartelle esistenti. Non li ho cancellati.
