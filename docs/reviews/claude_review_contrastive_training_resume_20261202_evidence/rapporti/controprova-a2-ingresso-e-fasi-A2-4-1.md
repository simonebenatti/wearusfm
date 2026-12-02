# Controprova del rilievo A2-4 (continuazione interrotta)

Esito: il fatto regge. Gravità corretta: **minore** (dichiarata: importante).

## Fatti controllati (LETTI nel clone, candidato 4bef3160; nessun codice eseguito)

1. Le due fasi usano la stessa cartella. `scripts/contrastive_run.py` r. 340-345: `phase == "resume"` chiama `validate_resume` sulla stessa `out_dir`. Una fase nuova con cartella esistente viene rifiutata ("new phase requires a new output directory"). Vero: la fase iniziale interrotta non si riprende nella stessa cartella.
2. `validate_resume` (r. 228-232) confronta gli SHA di `checkpoint.pt` e `summary.json` con i pin della release. Con `ckpt_every` 500 il trainer riscrive `checkpoint.pt` a 5.500 (run.py r. 1815). Uno stop per `time_limit` passa da `save()` (run.py r. 1829-1830, eseguito se non c'è errore numerico). In tutti e due i casi il pin cambia e la ripresa viene rifiutata. Vero.
3. Interruzione prima di 5.500 (per esempio un nodo perso): checkpoint e summary restano quelli pinnati, `validate_resume` passa. Poi r. 379 apre `numeric_profile.resume19618.rank{r}.json` con `open("x")` (nome in r. 260-263). Il file esiste già: `FileExistsError` su ogni rank, prima di `R.train`, quindi senza STOP. Vero.
4. Le ricevute `ddp_resume_warmup.step0005001.rank{r}.json` usano anch'esse `open("x")` (ddp_resume.py r. 68). Un `OSError` diventa `failure`; il trainer imposta `numerical_failure` e si ferma (run.py r. 1647-1650), scrivendo STOP (r. 1838). Vero.
5. Documento `docs/contrastive_training_resume_20261202.md`: non c'è una procedura di recupero né un costo di fase ripetuta. C'è solo, nella sezione «Dal verdetto tecnico al confronto scientifico», l'obbligo di archiviare con SHA i due file della prima fase prima della continuazione. Nemmeno `docs/decisioni.md` nel diff e `plan.json` ne parlano (grep su retry/rilan/interr/recuper: nessun risultato pertinente). Vero.

Non ho trovato elementi che confutino il rilievo.

## Perché minore e non importante

- Il codice si ferma in modo sicuro in tutti i casi. Non c'è un esito scientifico sbagliato e non si spreca calcolo oltre il job interrotto.
- Per CLAUDE.md un retry cieco è comunque vietato. Ogni ripetizione richiede una decisione e una spesa nuove di Simone, fuori dall'inviluppo di 131/133,4 GPU-ore. Una frase nel protocollo non cambia questa necessità.
- Il prerequisito del recupero c'è già: i due file della prima fase archiviati con SHA, e `checkpoint_step0005000.pt` se 5.000 è in `keep_checkpoints` (non l'ho verificato).

La correzione proposta resta utile e costa poco. Basta una frase: nessun retry nella stessa cartella; il recupero si fa con una release nuova in una cartella nuova, dai file archiviati della fase 1; costo fino a un walltime di fase (8 h 10 x 4 GPU per C0).

## Non verificato

- Nessun esperimento su CPU: le deduzioni seguono il codice.
- Non ho controllato se una release nuova in una cartella nuova passi oggi i validatori. `validate_resume` non richiede i profili della fase 1, ma non l'ho eseguito.
