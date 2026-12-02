# Controprova del rilievo A2-1 (dichiarato: importante)

Esito: il fatto regge, la gravita' no. Gravita' corretta: **minore**.

## Che cosa ho fatto (solo LETTO, nessuna esecuzione di codice del candidato)
- LETTO `scripts/contrastive_source_compat.py` r. 145-166: `validate_historical_evidence` esige che l'inventario del
  sorgente corrente coincida con `manifest["current_sources"]` (r. 162). Il manifest descrive solo la transizione
  rivista del 18/11. Un sorgente nuovo fallisce quindi con «current execution source inventory/pins differ».
- LETTO `scripts/contrastive_prepare.py` r. 375-390: `authenticate_calibration` chiama quel controllo quando
  `receipt.source_sha256 != source_digest()`. LETTO `scripts/contrastive_run.py` r. 311: `validate_recipe` viene
  prima di `--recipe-only`/`--validate-only`. Il meccanismo descritto dal revisore e' coerente con il codice.
- `git diff --stat d7f62939..4bef3160` su `contrastive_source_compat.py` e `contrastive_prepare.py`: nessuna modifica.
  Il rifiuto e' quindi una conseguenza attesa del nuovo sorgente, non un difetto introdotto.
- Non ho rieseguito `recipe_check.py`/`chain_check.py`: mi fido dell'esecuzione del revisore (6 FAIL sul candidato,
  6 PASS sulla base), coerente con la lettura.

## Perche' non e' «importante»
1. Fallimento chiuso. Il rifiuto avviene al primo controllo dell'ingresso, prima della release e di ogni training.
   Non cambia nessun risultato scientifico, non spreca GPU-ore e non viola regole: nessun job puo' partire.
2. Gia' dichiarato nel protocollo, in forma generica. `docs/contrastive_training_resume_20261202.md` r. 18:
   «Il sorgente candidato viene rifiutato dal vecchio gate come previsto». R. 35: una release eseguibile richiede
   «un vincolo verificabile fra il nuovo sorgente e le ricevute storiche ammesse» e un «futuro adattamento».
   Il piano ha `training_approved=false`. Calibrazione e audit sono ricevute storiche: manca solo l'elenco esplicito.
3. Coperto da un passaggio successivo. L'adattamento e' un diff futuro che richiede la review di Claude. Se non
   coprisse calibrazione e audit, `--recipe-only` o `--validate-only` (CPU, secondi) lo mostrerebbero subito.
4. Le sei ricette sono gia' verificate in modo indipendente: `prepare_recipes.py` ne riproduce le impronte
   (verifica di Claude di oggi).

## Che cosa resta valido
Il protocollo nomina coorte e rapporto storico fallito, non calibrazione e audit, e non dice che oggi anche il
controllo delle ricette dall'ingresso fallisce. E' un'imprecisione nella specifica dell'adattamento.
Correzione: nella sezione «Dal verdetto tecnico al confronto scientifico» elencare tutte le prove storiche da
autenticare sotto il nuovo sorgente (ricevuta di calibrazione, audit, coorte, preflight). Nella review
dell'adattamento, esigere `--validate-only` verde sulle sei ricette.

## Non verificato
Nulla su CUDA/NCCL. Non ho rieseguito gli script del revisore.
