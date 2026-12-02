# Controprova del rilievo I-2 (a1-backward-neutro)

Rilievo: le ricevute non attestano su CUDA la ricostruzione dei bucket al 5.001. Gravità dichiarata: importante.

## Esito
Il fatto regge. La gravità «importante» non regge. La gravità corretta è **minore**.

## Fatto (LETTO)
- `src/wearusfm/training/ddp_resume.py` righe 65-66: la ricevuta contiene `before`, `after` e `failure`. Non c'è nessun dato sul reducer né sui bucket.
- `grep` di `rebuilt|bucket|_get_ddp` in `src/` e `scripts/contrastive_run.py` (ESEGUITO): nessun riferimento al layout DDP nel codice di produzione.
- `docs/contrastive_training_resume_20261202.md` riga 16: «La prima applicazione del nuovo codice su CUDA al confine 5.000 rimane da osservare».

## Perché non è «importante» (LETTO e dedotto)
1. **Il protocollo non afferma ciò che l'attestazione proverebbe.** Riga 16: la ricevuta attesta solo la neutralità; per l'identità col continuo «servirebbe quel termine di confronto». Nessuna decisione, soglia o criterio di accettazione del candidato dipende dalla ricostruzione al 5.001.
2. **Il caso peggiore è già noto e piccolo.** Se la ricostruzione non avvenisse, il 5.001 userebbe il layout iniziale. È la condizione del preflight storico: differenza di arrotondamento nella riduzione di un solo passo (report del 27/11, `update_observed: 545`, `ordinary` diverso dal continuo solo per l'ordine di somma). Su 19.618 passi, in bf16, non cambia il confronto fra bracci.
3. **Pari dose fra bracci conservata.** Il percorso al confine è identico per C0, CN e CR (`run.py`, ramo `contrastive_resume_warmup and restart_step == step`). Le tre coppie confrontano bracci trattati allo stesso modo.
4. **Costo e rischio nulli.** Il passaggio è neutro e verificato su tutti i rank con arresto collettivo (righe 63, 73-75). Un layout non ricostruito non fa fallire il job, non spreca GPU-ore e non viola regole registrate.
5. **L'analogia con il fork 544 è forte, non generica.** Il diagnostico usa lo stesso costruttore DDP di produzione: `contrastive_cn_restart_leg.py` riga 22 importa `wearusfm.training.run as trainer`; DDP si crea in `run.py` righe 435-438. Stessa torch 2.2 su Leonardo, stesso modello e stessa configurazione DDP. La ricostruzione è logica del reducer legata al primo backward di una nuova istanza DDP. Al 5.001 è una nuova istanza come al 545. Report del 27/11: `status: SUPPORTED`, tensori scientifici del warm uguali al continuo a 576.

## Che cosa resta vero
È una lacuna di osservabilità: un controllo gratuito renderebbe diretta la prova invece che per analogia. Merita una correzione senza nuovo giro di review, non un blocco della release. Va notato anche che `_get_ddp_logging_data` è un'API privata e riporta con un'iterazione di ritardo. Va quindi letta al 5.002 (o dopo il secondo backward vero) e trattata come informazione descrittiva, non come cancello.

## Verifiche fatte
- ESEGUITO: lettura di `ddp_resume.py` (75 righe), del diff di `run.py`, della riga 16 del documento, del `report.json` del 27/11; grep su 3 percorsi.
- Non verificato: comportamento del reducer su CUDA/NCCL al 5.001 (richiede Leonardo). Non ho rifatto l'esperimento giocattolo del revisore.
