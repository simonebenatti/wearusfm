# Controprova del rilievo I-1 (a8, gruppi DDP)

Esito: il rilievo REGGE. Gravità corretta: importante.

## Verifiche ESEGUITE (solo letture nel clone, nessuna scrittura)
- `grep -rln _get_ddp_logging_data src scripts`: 2 file soltanto, `scripts/contrastive_target_resume.py` e
  `scripts/diagnostics/contrastive_common_checkpoint.py`. Nessuno in `run.py`, `ddp_resume.py`, `contrastive_run.py`.
- `grep ddp.jsonl`: i file `trace-*.ddp.jsonl` li scrivono solo strumenti diagnostici
  (`contrastive_target_resume.py:204`, `contrastive_common_checkpoint.py:141`, `contrastive_cn_restart_compare.py:355`).
  Il percorso di produzione non li scrive.
- `ddp_resume.py` (funzioni `_boundary` e `prepare_reducer`, righe ~30-75 lette): la ricevuta contiene impronte di stato,
  buffer, RNG, ingresso e `grad_none`; nessun campo sui gruppi.
- Diff di `run.py`: `summary["contrastive_resume_warmup"] = {policy, checkpoint_step, applied_before_update}`; nessun dato sui gruppi.
- `benchmark_execution_20261121/C0`: nessun file `*ddp*` (CN e CR ne hanno 4 ciascuno). Per C0 i gruppi non sono mai stati osservati.
- Traccia CN rank 0 al 545: `bucket_sizes` 114202292, 68480 e 7 gruppi ricostruiti, come detto dal revisore.

## Tentativi di confutazione falliti
- «La ricevuta del backward preparatorio basta»: no. Prova la neutralità (stato prima = dopo), non quali gruppi usa l'update vero.
- «L'ordine è comunque già noto»: per CN e CR solo dal batch del passo 1/545; al 5.001 l'ordine nasce dal batch del 5.001
  sul rank 0. Non esiste osservazione; per C0 nessuna.

## Gravità
Non bloccante: l'effetto possibile è di solo arrotondamento e il documento non asserisce l'identità col continuo.
Importante perché il backward preparatorio esiste proprio per fissare i gruppi, e la sua efficacia in produzione resta
non verificabile dopo il lancio: il dato non si recupera a posteriori. Correzione a costo quasi nullo (leggere
`_get_ddp_logging_data()` dopo almeno due forward, per il ritardo del log) da fare prima della release.

## Non verificato
Nulla su CUDA/NCCL; l'esperimento Gloo del revisore non è stato rieseguito.
