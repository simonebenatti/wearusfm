# Controprova del rilievo A2-3 (archiviazione della prima fase)

Esito: il fatto regge, la gravità «importante» no. Gravità corretta: **minore**.

## Che cosa regge (LETTO)
- `src/wearusfm/training/run.py` r. 1503: `config.json` viene riscritto dal rank 0 a ogni avvio.
- r. 1888: `summary.json` viene riscritto alla fine del run. Sono gli unici due punti di scrittura (grep eseguito).
- `scripts/contrastive_run.py` r. 227-257, `validate_resume`: confronta lo sha di `checkpoint.pt` e `summary.json` con i pin della release, ma non chiede nessuna copia archiviata.
- `docs/contrastive_training_resume_20261202.md`, ultimo capoverso di «Dal verdetto tecnico al confronto scientifico»: l'archiviazione con SHA è solo una frase.

## Perché la gravità è più bassa
1. **Nessun effetto sul risultato scientifico.** `checkpoint_step0005000.pt` non viene riscritto. `metrics.jsonl`, `fixed_eval.jsonl` e `pose_panel.jsonl` vanno in append. La lettura della posa a 5.000 e la valutazione a 19.618 non usano il summary né il config della prima fase.
2. **Il config non si perde davvero.** Le sei ricette sono riproducibili da `prepare_recipes.py`: Claude oggi ha riottenuto le sei impronte del piano. Anche il checkpoint porta `config` (letto da `validate_resume`, r. 252).
3. **C'è per forza un passaggio umano fra le fasi.** La release della continuazione deve fissare `resume_checkpoint_sha256` e `resume_summary_sha256` (r. 230-231). Questi sha esistono solo dopo la fine della prima fase. Quindi la continuazione non si può mettere in catena `afterok`. Serve una release nuova, scritta dopo aver letto quei file, e la sua review. È il punto naturale per raccogliere i file sul Mac. La raccolta è già un compito dell'operatore secondo CLAUDE.md.
4. **Il candidato non è eseguibile.** `plan.json` ha `training_approved: false` (letto, r. 3). Il protocollo dice che il validatore va ancora adattato prima di qualunque release. Il vincolo di archiviazione può entrare in quella release senza rifare questo diff.
5. **Costo nel caso peggiore limitato.** Se il summary va perso e la continuazione fallisce, il recupero da `checkpoint_step0005000.pt` richiede una release nuova. Nel caso peggiore si ripete la prima fase: circa 7,1-7,4 GPU-ore per braccio (preventivo, tabella). Sono dati di consuntivo, non scientifici.

## Che cosa resta da fare (proposta)
Mettere nella checklist della release di continuazione una condizione: copia di `summary.json` e `config.json` della prima fase raccolta sul Mac e committata, con sha uguale al pin, prima dell'invio. Aggiungere il controllo che lo sha di `checkpoint_step0005000.pt` sia uguale a quello di `checkpoint.pt`. Non serve cambiare il codice di questo candidato.

## Verifiche
- ESEGUITO: grep delle scritture di `summary.json`/`config.json` in run.py (2 punti, r. 1503 e 1888); lettura di `validate_resume` e del protocollo; grep di `training_approved` nel piano (false).
- NON verificato: uguaglianza byte per byte fra `checkpoint_step0005000.pt` e `checkpoint.pt` su CUDA. Richiede CUDA. Non ho rifatto gli esperimenti CPU del revisore.
