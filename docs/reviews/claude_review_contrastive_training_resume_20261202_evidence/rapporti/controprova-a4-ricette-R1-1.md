# Controprova del rilievo R1 di a4-ricette

Candidato `4bef3160`, base `d7f62939`. Nessuna rete, nessun comando di invio o di coda. Il clone non è stato modificato.
Cartella di lavoro: `/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume/agents/controprova-a4-ricette-R1-1/` (solo `t.py`).

## Esito: il fatto regge. Gravità corretta: minore (non importante).

### Che cosa ho ESEGUITO
Script mio `t.py`: importa `contrastive_run` e `contrastive_prepare` dal clone (sorgente del candidato).
Chiama `validate_recipe(raw, "training", receipt, calibration/)` e `validate_cohort(cohort.json, calibration_report.json, calibration/, ricetta)`
sulle sei ricette materializzate da Claude.
- `source_digest()` = `65b1e83eeaaf…`; provenienza della calibrazione = `40d39f568958…`.
- 12 chiamate su 12 falliscono con `ValueError('historical evidence compatibility: current execution source inventory/pins differ')`.
- Pila identica in tutte: `contrastive_prepare.py:381` → `:292` (`validate_historical_evidence("calibration_run", folder)`) → `contrastive_source_compat.py:162`.
Quindi il primo cancello che respinge è l'autenticazione della calibrazione, prima del pin `source_sha256` della coorte (`contrastive_run.py:62-63`).

### Che cosa ho LETTO
- `contrastive_prepare.py:288-292`: se `provenance.source_sha256 != source_digest()`, si passa al validatore di compatibilità.
- `contrastive_source_compat.py:161-162`: confronta l'intero inventario attuale con `manifest["current_sources"]`; ogni cambio di sorgente lo fa fallire.
- `contrastive_run.py:47` (`validate_recipe` → `calibrated_configs`) e `:59` (`validate_cohort` → `authenticate_calibration`), usati anche da `--recipe-only` (`:311`).
- Nessun file di test del diff chiama `validate_recipe`, `validate_cohort` o `contrastive_source_compat` (grep sul diff dei test: 0 righe).
- Documento, riga 35: cita come ostacoli solo il rapporto fallito e la coorte con altro sorgente. Riga 18: dichiara che le sei configurazioni sono state ricostruite «dal sorgente congelato».

## Perché la gravità scende a minore
- I validatori falliscono in modo chiuso: con il sorgente nuovo nessun job può partire da queste ricette. Non c'è rischio di un run sbagliato né di GPU sprecate.
- Il piano ha `status REVIEW_REQUIRED` e `training_approved false`. Il documento (riga 35) chiede già, prima della release, un «vincolo verificabile fra il nuovo sorgente e le ricevute storiche ammesse». La calibrazione è una di quelle ricevute. Manca solo la sua menzione esplicita.
- Qualsiasi adattamento futuro che chiami `validate_recipe` sulle evidenze vere lo scoprirebbe subito.
- Resta un'imprecisione del documento: l'elenco degli ostacoli è incompleto. Va corretto, ma non cambia l'esito della review.

## Controllo proposto
Nel documento nominare anche `calibration_run` e `calibration_receipt` fra le evidenze da autenticare col sorgente nuovo.
Nella release, un test che faccia passare le sei ricette da `validate_recipe("training")` e `validate_cohort` con le evidenze archiviate.

## Non verificato
Nulla su CUDA/NCCL. Non ho riprodotto il secondo cancello (pin della coorte) saltando l'autenticazione: lo leggo a `contrastive_run.py:62-63`.
