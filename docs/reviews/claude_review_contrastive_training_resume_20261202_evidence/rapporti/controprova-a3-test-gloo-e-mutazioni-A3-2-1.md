# Controprova del rilievo A3-2 (lente dei fatti)

Rilievo: le guardie della politica in `run.py` (~1314, 1324-1326), in `validate_release` (riga 172) e il collegamento in `main()` (riga 388) non sono testati.

## Esito: il fatto regge. Gravità corretta: minore (dichiarata: importante).

## Che cosa ho controllato (solo LETTO, nessun pytest rieseguito, nessuna mutazione rifatta)

1. Il codice c'è ed è corretto alla lettura.
   - `run.py:1314-1315`: `contrastive_resume_warmup` richiede contesto distribuito, braccio contrastivo e non calibrazione, altrimenti ValueError.
   - `run.py:1324-1326`: alla ripresa il marcatore del checkpoint deve valere `POLICY` se la politica è accesa, `None` se spenta.
   - `run.py:1493`: il marcatore `ddp_resume_policy` entra nel checkpoint solo con la politica accesa. Quindi con C14 la fase iniziale non lo scriverebbe: affermazione vera.
   - `contrastive_run.py:172`: la release di training deve portare `RESUME_POLICY`; le altre fasi `None`.
   - `contrastive_run.py:388`: `contrastive_resume_warmup=(a.stage == "training")`.
2. Nessun test copre questi punti.
   - `grep` di `contrastive_resume_warmup|ddp_resume_policy|RESUME_POLICY` in `tests/`: solo `test_contrastive_training_warmup.py` e `test_contrastive_run.py`.
   - `test_contrastive_training_warmup.py` righe 61, 67, 76: sempre `contrastive_resume_warmup=True` con contesto Gloo attivo e checkpoint con marcatore. Nessun caso storico/inverso, nessun caso non distribuito.
   - `test_contrastive_run.py`: le chiamate a `validate_release` (righe 31, 92, 99, 102, 112) usano solo lo stadio `calibration`; la fixture (righe 82-86) non ha la chiave `ddp_resume_policy`, e la lista di mutazioni (righe 93-95) non la tocca. Nessun caso di training.
   - `runner.main()` è chiamato solo nei percorsi `--validate-only` e `--recipe-only` (righe 123, 130), che non arrivano a `R.train`.
   - Il test con `RESUME_POLICY` (righe 176-215) esercita `validate_resume`, non le tre guardie del rilievo.
   Coerente con le mutazioni sopravvissute R07, R10, C01, C02, C14 del rapporto A3 (non le ho rieseguite).
3. Vero anche che C14 viene fermata prima della continuazione: `validate_resume` (`contrastive_run.py:252-257`) vuole il marcatore nel checkpoint e il riepilogo `{"policy": RESUME_POLICY, ...}`, ed è testata (caso `legacy`, riga 191-192).

## Perché minore e non importante

- Oggi il codice è corretto: il rilievo è una lacuna di protezione contro regressioni future, non un errore presente.
- La release fissa `source_sha256 == source_digest()` (`contrastive_run.py:174`): il codice che gira è quello rivisto; una regressione richiederebbe codice nuovo e una release nuova, con nuova review.
- L'unica mutazione con costo (C14) non produrrebbe un risultato scientifico sbagliato: alla partenza da zero il backward preparatorio non avviene comunque; la continuazione sarebbe rifiutata dal controllo testato. Le 21,73 GPU-ore non le ho verificate e dipendono da quella regressione ipotetica.
- R07/R10/C01/C02 sono guardie di difesa ridondanti con altri controlli (validate_resume, stadio, release fissata).

## Controllo proposto
Aggiungere i casi negativi indicati dal revisore (ripresa storica con politica accesa e inverso, chiamata non distribuita, release di training senza o con politica sbagliata) e un test che legga il valore passato da `main()` a `R.train` con `R.train` sostituito. Non serve bloccare la release.

## Non verificato
Nessuna esecuzione: non ho rieseguito pytest né le mutazioni. Nulla su CUDA/NCCL.
