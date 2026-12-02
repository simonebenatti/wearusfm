# Controprova del rilievo A2-1 (candidato 4bef3160)

Esito: il fatto regge. Gravità corretta: minore (dichiarata: importante).

## Che cosa ho ESEGUITO
- recipe_check.py del revisore sul clone candidato (sola lettura, PYTHONDONTWRITEBYTECODE=1):
  source_digest 65b1e83eeaaf, sorgente della ricevuta di calibrazione 40d39f568958.
  validate_recipe(stage training): FAIL su 6 ricette su 6, «historical evidence compatibility: current execution source inventory/pins differ».
- Stesso script su un albero della base d7f62939 estratto con git archive (src, scripts, baseline T100-G,
  contrastive_comparison_20261116, plan.json di contrastive_targets_20261118): source_digest 40d39f568958
  = sorgente della ricevuta; PASS su 6 ricette su 6.
- git status --porcelain del clone: 0 righe prima e dopo. Cartella temporanea cancellata.

## Che cosa ho LETTO
- scripts/contrastive_run.py r. 48: validate_recipe chiama calibrated_configs per benchmark/training; r. 311: main la chiama
  prima di --recipe-only e di qualunque release.
- scripts/contrastive_prepare.py r. 383-385: se receipt.source_sha256 != source_digest() si passa a validate_historical_evidence.
- scripts/contrastive_source_compat.py r. 161-162: confronta l'inventario attuale con current_sources del manifest del 18/11
  (current_source_sha256 46938f31...), prima del ramo per tipo (r. 183-194). Quindi fallisce anche per kind 'audit'.
  Il candidato cambia src/wearusfm/training/run.py e aggiunge ddp_resume.py: l'inventario cambia per forza.
- validate_cohort (contrastive_run.py r. 60) chiama authenticate_calibration per prima: stesso rifiuto.

## Perché non «importante»
- Il rifiuto è sicuro (fail-closed): nessun job parte, nessuna GPU spesa; --validate-only lo mostrerebbe prima dell'invio.
- Il protocollo lo riconosce in parte: r. 18 «Il sorgente candidato viene rifiutato dal vecchio gate come previsto»;
  r. 35 chiede «un vincolo verificabile fra il nuovo sorgente e le ricevute storiche ammesse» e un «futuro adattamento»;
  plan con training_approved=false; decisioni.md: «la pubblicazione dell'adattamento delle ricevute» è fase successiva.
- Manca solo l'elenco esplicito: calibrazione e audit non sono nominati, e non si dice che anche validate_recipe /
  --recipe-only falliscono. È un'imprecisione di perimetro dell'adattamento, utile da scrivere, che non cambia l'esito.

## Correzione proposta
Nel protocollo, elencare le evidenze che l'adattamento deve autenticare sotto il nuovo sorgente: ricevuta di calibrazione,
audit, coorte, preflight. Alla release, eseguire validate_recipe e --validate-only sulle sei ricette prima del checkout.

## Non verificato
Nulla che richieda CUDA/NCCL serve per questo rilievo. Non ho rieseguito chain_check.py (audit, coorte, preflight):
per audit e coorte la conclusione è dedotta dal codice letto sopra.
