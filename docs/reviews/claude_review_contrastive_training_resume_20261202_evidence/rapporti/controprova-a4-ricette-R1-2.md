# Controprova di a4-ricette R1 (seconda)

Esito: il fatto regge, la gravità no. Gravità corretta: **minore**.

## Che cosa ho verificato (solo LETTO, nessuna esecuzione)
- `scripts/contrastive_prepare.py:288-292`: se `provenance.source_sha256 != source_digest()`, `authenticate_calibration` chiama `validate_historical_evidence("calibration_run", ...)`.
- `scripts/contrastive_source_compat.py:161-162`: quel validatore confronta l'inventario corrente con il manifest di un'altra modifica, quindi con un sorgente nuovo fallisce con «current execution source inventory/pins differ».
- `scripts/contrastive_run.py:47` (`calibrated_configs`) e `:59` (`authenticate_calibration` in `validate_cohort`, prima del pin di riga 62-63): l'ordine dei cancelli descritto dal revisore è esatto.
- Non ho rieseguito `check_recipes.py`: il percorso di codice è univoco e coerente con l'errore riportato.

## Perché la gravità «importante» non regge
1. Il candidato non è una release. `plan.json` ha `status: REVIEW_REQUIRED`; il documento (sezione «Dal verdetto tecnico al confronto scientifico», riga 35) dice che `training_approved=false` e che una release eseguibile richiede ancora «un vincolo verificabile fra il nuovo sorgente e le ricevute storiche ammesse». La riga 18 aggiunge: «Il sorgente candidato viene rifiutato dal vecchio gate come previsto». Il rifiuto è quindi atteso e dichiarato.
2. Il guasto è a chiusura sicura. Se il futuro adattamento dimenticasse la calibrazione, `validate_recipe` (anche `--recipe-only`) e `validate_cohort` fallirebbero prima di qualunque job GPU. Nessun training sprecato, nessun risultato scientifico alterato, nessuna regola violata.
3. Il testo del documento elenca per nome solo i rapporti storici e la coorte, ma la formula «ricevute storiche ammesse» copre in generale le evidenze legate al sorgente vecchio. La lacuna è di completezza dell'elenco, non di sostanza.

## Che cosa resta valido
- È utile scrivere nel futuro adattamento che vanno autenticati anche `calibration_run` e `calibration_receipt` sotto il sorgente nuovo.
- Il test proposto (sei ricette attraverso `validate_recipe("training")` e `validate_cohort` con le evidenze archiviate) va chiesto per la release, non per questo candidato.

## Non verificato
Nulla su CUDA/NCCL. Non ho eseguito codice.
