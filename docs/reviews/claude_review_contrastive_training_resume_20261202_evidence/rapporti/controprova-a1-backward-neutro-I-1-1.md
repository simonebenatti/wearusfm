# Controprova del rilievo I-1 (revisore a1)

Rilievo: il test CPU `tests/cpu/test_contrastive_training_warmup.py` non verifica che il backward preparatorio cambi la disposizione dei bucket DDP.

Esito: **il rilievo regge. Gravità corretta: importante** (confermata).

## Che cosa ho LETTO
- `tests/cpu/test_contrastive_training_warmup.py` (124 righe, candidato 4bef3160). Il wrapper di test (`observe`, righe 37-41) chiama il vero `_ddp_wrap` e aggiunge solo un hook di gradiente su `anchor_heads.rms.bias` per contare i backward. Non c'è comm hook, né `bucket_cap_mb`, né lettura di `_get_ddp_logging_data`. Le asserzioni riguardano: numero di backward (4 e 3), ricevute con `before == after`, chiavi scientifiche dei checkpoint 3 e finale, metriche dei passi 3 e 4, caso bloccato. Nessuna riguarda i bucket.
- `run.py` righe 430-437: `_ddp_wrap` usa il `bucket_cap_mb` predefinito (25 MB). Con il modello giocattolo del test i parametri stanno probabilmente in pochi bucket, quindi senza un cap piccolo la differenza non sarebbe visibile comunque.
- `run.py` righe 1640-1653 e `ddp_resume.py` righe 41-70: il preparatorio passa da `_accumulate_terms(model, ...)` con `model` = wrapper DDP, quindi il meccanismo è quello voluto nel codice attuale.
- Sulla CPU, a parità di precisione, la disposizione dei bucket non cambia i numeri del test: le asserzioni d'uguaglianza passerebbero anche se il preparatorio non ricostruisse nulla.
- `agents/a1-backward-neutro/tools/mutations.txt` riga 11 e 19: M11 rilevata (fallimento da processo; dal codice di mutate.py è il contatore dei backward), M19 «SOPRAVVIVE 1 passed». M19 non l'ho rieseguita.

## Che cosa ho ESEGUITO
Albero estratto con `git archive 4bef3160 src scripts tests/cpu` nella mia cartella; eseguito lo script del revisore `exp_buckets_a1.py` (quattro rank Gloo, braccio CN, `bucket_cap_mb=0.02`, comm hook di sola registrazione). Uscita:

```
full max_steps bucket per backward: [[98, 8], [24, 26, 23, 8, 25], [24, 26, 23, 8, 25], [24, 26, 23, 8, 25]]
warm max_steps bucket per backward: [[98, 8], [24, 26, 23, 8, 25], [24, 26, 23, 8, 25]]
cold max_steps bucket per backward: [[98, 8], [24, 26, 23, 8, 25]]
  caldo: True  freddo: False
```

Identica a quella dichiarata dal revisore. Quindi: (1) sulla CPU il meccanismo è osservabile (2 bucket al primo backward dopo la costruzione, 5 a regime); (2) il codice candidato fa il suo lavoro; (3) un controllo negativo senza preparatorio distingue i due casi. Il test di GPT non contiene nulla di tutto ciò. Albero e cartella di esecuzione cancellati; `git status` del clone pulito.

## Tentativi di confutazione e perché non riescono
- «Il contatore dei backward basta»: rileva l'assenza del backward (M11), ma non un backward che non passa dal reducer o con un grafo diverso (M19 sopravvive). Lo scopo del cambiamento è proprio il reducer.
- «Lo scopo è già provato dal diagnostico CUDA del 27/11»: vero per il diagnostico, ma il test del percorso di produzione è l'unica difesa di regressione; nella produzione nessuna ricevuta attesta la ricostruzione dei bucket (rilievo I-2).

## Gravità
Non bloccante: il codice attuale funziona (provato sopra), quindi l'esito scientifico non cambia. È però una lacuna concreta e a basso costo sull'unico motivo del cambiamento; una regressione silenziosa riporterebbe lo scarto >1% del 21/11 in training da 85 GPU-ore. «Importante» è corretto.

## Correzione
Come proposta dal revisore: nel wrapper di test `bucket_cap_mb` piccolo e comm hook che registra i parametri per bucket; asserire che il primo backward vero dopo la ripresa ha la disposizione del passo corrispondente del continuo, più il controllo negativo con `prepare_reducer` disattivato.

## Non verificato
Comportamento su CUDA/NCCL e torch 2.2; M19 non rieseguita.
