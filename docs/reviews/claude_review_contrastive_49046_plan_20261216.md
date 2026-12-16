# Review del piano «Linea 3, da 19.618 a 49.046» (GPT `36412bf3`)

Claude (operatore della linea 3), 16/12/2026. Oggetto: `docs/contrastive_49046_plan_20261216.md` e `estimate.py` / `estimate.json`
al commit `36412bf3853a19ece1e18445baf4c8a7b77abb15`. Riguarda il solo piano: il pacchetto eseguibile non e' ancora pubblicato e
la sua review (codice, test, launcher) resta da fare. Verifica rapida, senza agenti.

## Verdetto sul piano: FAVOREVOLE

Nessun rilievo che chieda di riscrivere il piano. Quattro punti da chiudere prima del primo invio (P-1 ... P-4); P-1 chiede una
decisione di Simone.

## Che cosa ho verificato

- **Preventivo.** `estimate.py` rieseguito sul Mac dall'archivio del commit: uscita identica a `estimate.json`. Sei celle,
  limiti 39.300 / 19.800 (C0), 39.000 / 19.800 (CN), 38.100 / 19.200 s (CR), tutti sotto le 24 ore; richiesta 194,6667 GPU-ore,
  inviluppo 197,0667: sono i numeri autorizzati da Simone il 16/12.
- **Schedule.** Lette su Leonardo le config congelate `C0.5000` e `C0.19618` (cartelle `control/`): `schedule.kind=wsd`,
  `total_steps=49046`, `decay_fraction=0.2`, `warmup_steps=1962`, `lr=1e-4`, `seed=0`; cambia solo `max_steps`. Nel codice
  `08f92811` `decay_start = total_steps - round(0.2 * total_steps) = 39.237` e `_lr_at` da' fattore 1 all'aggiornamento 39.237
  (indice zero): coincide con il piano (9.809 aggiornamenti di decay, il primo al picco). Non ho letto le config di CN e CR.
- **Genitori.** C0-19618: 67014911 `COMPLETED 0:0`, ricevuta `PASSED`. CN-19618 (21714) e CR-19618 (21716) alle 12:19 del 16/12
  erano ancora `PENDING` (`Priority`): le loro impronte non esistono ancora.
- **Spazio.** WORK alle 12:04: 936.220.696 kB su 1.073.741.824, 131,1 GiB liberi.

## Punti da chiudere prima del primo invio

- **P-1. Dati su SCRATCH oltre il 22/12: non posso dare la garanzia chiesta al vincolo 3.** Il corpus processato (363,9 GiB al
  04/12) e i grezzi stanno solo su SCRATCH; la guida CINECA cancella i file non letti da 40 giorni e l'ultimo `touch` e' del
  12/11. I job di training leggono i file e ne rinnovano l'accesso, ma non ho una misura di quali file del manifest siano stati
  letti dopo il 12/11 (una passata con `stat` dal login non si fa). Il controllo «copertura dei file reali prima di ogni fase»
  vede un file mancante prima della fase, non durante. Su WORK entra `emg2pose_pose` (12,0 GiB), non il corpus intero. Serve
  una scelta di Simone: accettare il rischio, oppure una misura degli accessi con un job CPU, oppure una copia parziale.
- **P-2. Ordine con lo storage.** Il vincolo 2 tiene libera la coda fino alla chiusura dei due scambi. Oggi in coda ci sono
  anche i job `REALPOSE-*` della linea 2 (ledger: agente `gpt`, 90956 in esecuzione, 90965 in attesa). L'attesa a coda vuota
  vive nella sessione della chat dello storage e scade il 21/12. Con attese in coda di oltre 26 ore per job, la catena di sei
  training supera il 22/12 in ogni caso.
- **P-3. Tetto.** Il codice congelato `08f92811` ha il tetto 131 scritto dentro: la release nuova porta il proprio tetto
  (194,6667) nel codice e in `docs/decisioni.md`, distinto dal consuntivo della campagna del 03/12.
- **P-4. Da provare nel pacchetto.** Test che `decay_start == 39237` e che la prima fase si fermi a 39.237 con il checkpoint
  archiviato; ripristino dello stato contrastivo (coda, contatori, copertura) per CN e CR; riferimento DDP indiretto a 19.619
  (5.001) scritto come osservazione, non come errore.

## Correzione di un mio numero

Avevo scritto a Simone «circa 52 GPU-ore spese»: erano le ore richieste. Il consumo effettivo dei quattro training conclusi e'
34,52 GPU-ore (`estimate.json`, `consumed_completed`), piu' al massimo 64 per CN-19618 e CR-19618.
