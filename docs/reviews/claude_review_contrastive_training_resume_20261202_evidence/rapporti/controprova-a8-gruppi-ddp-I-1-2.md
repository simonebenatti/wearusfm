# Controprova del rilievo I-1 di a8 (gruppi DDP non registrati)

Esito: il fatto regge, la gravità no. Gravità corretta: **nota** (non «importante»).

## Il fatto (LETTO, ESEGUITO grep)
- `grep -rn "_get_ddp_logging_data\|rebuilt_bucket" src scripts` (escluso `diagnostics`): una sola occorrenza, `scripts/contrastive_target_resume.py:194-197`, fuori dal percorso di produzione. Né `run.py`, né `ddp_resume.py`, né `contrastive_run.py` registrano i gruppi.
- `ddp_resume.py:24-40` (`_boundary`): impronte di stato, batch, bersagli e RNG; nessun campo sui gruppi. `run.py` (diff): `summary["contrastive_resume_warmup"]` = policy, checkpoint_step, applied_before_update.
- Quindi è vero: l'ordine ricostruito al 5.001 e quello di C0 non saranno osservati.

## Perché non è «importante» (lente delle conseguenze)
1. **Nessun criterio dipende dall'ordine.** Il protocollo (`docs/contrastive_training_resume_20261202.md:16`) dichiara che l'identità con un continuo fino a 19.618 non è asserita, perché manca quel termine di confronto. Nessuna regola in `docs/decisioni.md` usa l'ordine dei gruppi per la ripresa a 5.000 (grep su `bucket|ordine|continuo`: solo le voci del preflight a 544).
2. **Non cambia il risultato scientifico.** Il confronto è fra bracci a pari dose. Tutti e tre seguono la stessa regola di ripresa. Un ordine diverso cambia solo l'arrotondamento della somma fra GPU (6,62e-8 relativo al 545, voce del 02/12 in `decisioni.md:8429`). Su 14.618 passi questa perturbazione si comporta come rumore numerico comune a ogni run lungo, senza un continuo con cui confrontarlo.
3. **Non cambia costo né rischio dei job.** Lo stesso revisore propone che una differenza «si registra e non ferma il run»: l'osservazione non attiva nessuna decisione. Con `find_unused_parameters=False` l'insieme dei parametri è fisso; un ordine diverso non fa fallire DDP.
4. **Già in gran parte coperto dalle evidenze.** Lo stesso rapporto a8 mostra un solo ordine (`6b7e9a804d`) in 7 run su 7 (28 tracce), con rank 0 che cambia posa, pesi, coda e diagnostiche; e su CPU/Gloo l'ordine coincide nei tre bracci. Per C0 la prima fase ripete il passo 1 del benchmark con pesi 0 in tutti i bracci (`jepa.py:270-275` tiene i termini nel grafo).
5. Aggiungerlo ora richiede codice nuovo su un'API privata (`_get_ddp_logging_data`) e un altro giro di review, per un dato solo descrittivo.

## Che cosa resta
Un'osservazione utile ma facoltativa: se GPT tocca comunque il codice, scrivere `rebuilt_bucket_sizes` e `rebuilt_per_bucket_param_indices` nel summary a fine fase. Non è una condizione della release.

## Verifiche fatte
- ESEGUITO: grep sopra (1 occorrenza fuori produzione); grep su `docs/decisioni.md` e sul documento di protocollo.
- LETTO: `ddp_resume.py` intero; diff di `run.py` (righe del summary e della chiamata a `prepare_reducer`); rapporto a8.
- Non verificato: nulla su CUDA/NCCL; non ho rieseguito gli esperimenti di a8.
