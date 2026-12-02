# Controprova del rilievo A5-1 (uscite su WORK invece che su SCRATCH)

Esito: il fatto regge in parte, la gravità no. Gravità corretta: **nota** (promemoria per la release), non «importante».

## Che cosa è vero
- LETTO: il protocollo `docs/contrastive_training_resume_20261202.md` non nomina una radice per uscite e log. Il piano `training_proposal_20261202/plan.json` non ha campi di percorso.
- LETTO: `scripts/contrastive_job.py:82-86` rifiuta uscite fuori da `$WORK/wearusfm_runs`. `scripts/slurm/contrastive_preflight_gpu.sbatch:12-13` scrive i log in `/leonardo_work/.../wearusfm_runs/logs`.

## Perché non è «importante» per questo candidato
1. Quel wrapper non è il wrapper dei training. ESEGUITO: `git diff --name-only d7f62939..4bef3160 | grep -c -E "contrastive_job|sbatch"` dà 0, il candidato non lo tocca. LETTO: `contrastive_job.py:75-79` accetta solo un job che coincide con una cella fissa del PREFLIGHT rivisto (`cells[0]['seconds'] == allocated_seconds`, id, braccio, ripetizione). Lo sbatch usa `boost_qos_dbg` con `--time=00:30:00`. Non può lanciare job da 2 h 50 o 8 h 10. Quindi i training richiedono comunque un wrapper nuovo nella release. Non c'è un «unico wrapper» che imporrebbe WORK ai training.
2. Il candidato non è una release. LETTO: `plan.json` ha `"training_approved": false` e `"submit_jobs": false`. Il protocollo (sezione «Dal verdetto tecnico al confronto scientifico») dice che servono ancora l'adattamento del validatore, la decisione di spesa di Simone e una release distinta. Checkout e lanci spettano a Claude dopo la release.
3. La scelta delle uscite è dell'operatore, oggi Claude (disposizione del 27/11 in CLAUDE.md). La regola del 27/11 «le prossime cose salvale su scratch» vale per tutte le linee e la conosce chi scrive la release. Non è un errore del codice di ripresa né del preventivo.
4. Costo e rischio: circa 5 GB in tutto (stima del revisore, non rifatta) non cambiano il preventivo GPU né il risultato scientifico. La quota WORK è stretta, ma il wrapper nuovo deve comunque essere scritto: basta fissare lì la radice.

## Che cosa resta, come nota per la release
- Il wrapper di training della release fissi uscite e log sotto `$SCRATCH/wearusfm_runs/{results,logs}`.
- La release preveda la copia o il rinfresco dei checkpoint 5.000 e 19.618 contro la cancellazione a 40 giorni, perché servono alle valutazioni. Il protocollo già chiede di archiviare con SHA i file della prima fase prima della continuazione: va detto dove.

## Che cosa non ho verificato
- Non ho rifatto la stima di 5,1 GB.
- Non ho controllato dove il diagnostico del 27/11 ha scritto le sue uscite (nelle ricevute ho trovato su WORK solo gli ingressi, cioè i checkpoint storici).
