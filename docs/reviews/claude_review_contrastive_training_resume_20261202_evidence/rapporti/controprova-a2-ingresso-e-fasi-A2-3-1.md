# Controprova del rilievo A2-3 (archiviazione della prima fase)

Esito: il rilievo REGGE. Gravità corretta: importante.

## Che cosa ho LETTO (clone, candidato 4bef3160)
- `src/wearusfm/training/run.py` r. 1502-1503: con `ctx.is_main` il trainer scrive `config.json` a ogni avvio. La scrittura non dipende da `resume_state`, quindi vale anche alla ripresa. La continuazione ha `max_steps` 19618 invece di 5000, quindi il file viene riscritto con un contenuto diverso.
- `run.py` r. 1888: alla fine `summary.json` viene riscritto con `write_text`.
- `run.py` r. 1556-1558: `metrics.jsonl`, `fixed_eval.jsonl` e `pose_panel.jsonl` sono aperti in append, quindi la loro storia resta.
- `run.py` r. 1813-1817: con `wsd` il trainer salva `checkpoint_step{step:07d}.pt` per i passi in `keep_checkpoints`. Nelle ricette (`ricette/*.19618.config.json` r. 157) e in `prepare_recipes.py` r. 32-34 i `keep_checkpoints` sono gli ENDPOINTS, 5000 compreso. Quindi `checkpoint_step0005000.pt` resta; `checkpoint.pt` viene sovrascritto ai salvataggi successivi.
- `scripts/contrastive_run.py` r. 227-257 (`validate_resume`): controlla lo sha di `checkpoint.pt` e `summary.json` contro i pin della release e il contenuto della prima fase. Non esige copie archiviate e non confronta `checkpoint_step0005000.pt` con `checkpoint.pt`.
- `docs/contrastive_training_resume_20261202.md` r. 35: «I due file della prima fase vanno archiviati con SHA prima che la continuazione aggiorni `checkpoint.pt` e `summary.json`». È solo una consegna a parole. `grep` di `archiv` in `contrastive_run.py`: nessuna occorrenza.

## Tentativo di confutazione, senza successo
- I pin `resume_checkpoint_sha256` e `resume_summary_sha256` fissano l'identità dei due file, ma non ne conservano il contenuto. Dopo la riscrittura, il summary della prima fase non si recupera dal run.
- `checkpoint_step0005000.pt` copre il checkpoint, ma solo se è identico a `checkpoint.pt`. Il candidato non lo verifica. Non ho rifatto la prova CPU del revisore (10 su 10 identici); non l'ho verificato su CUDA.

## Perché importante e non bloccante
- Il training non diventa sbagliato e i job non falliscono. Si perde un'evidenza: hash finali, copertura, tempi e memoria della prima fase.
- La release della continuazione è ancora da scrivere (doc r. 35, «Il futuro adattamento»). Si può chiudere lì.

## Controllo proposto
La release o `contrastive_run.py`, prima di `train`, copia `summary.json` e `config.json` della prima fase con apertura esclusiva e verifica lo sha contro il pin. In più controlla che `sha(checkpoint_step0005000.pt) == sha(checkpoint.pt)`.

## Non verificato
Nulla su CUDA/NCCL. Non ho eseguito test né esperimenti: le prove sono tutte da lettura del codice.
