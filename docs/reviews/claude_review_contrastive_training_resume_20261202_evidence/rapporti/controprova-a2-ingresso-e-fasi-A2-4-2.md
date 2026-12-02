# Controprova del rilievo A2-4 (continuazione interrotta, recupero non dichiarato)

Esito: il fatto regge, la gravità «importante» no. Gravità corretta: **minore**.

## Che cosa ho fatto
Ho solo LETTO il codice e il protocollo. Non ho eseguito test né comandi che scrivono qualcosa.

## Il fatto regge
- `scripts/contrastive_run.py` r. 227-258: `validate_resume` legge `out_dir/checkpoint.pt` e `summary.json` e controlla i loro pin, `steps == 5000` e l'assenza di STOP. Dopo un'interruzione con checkpoint salvato a 5500 i pin non tornano più.
- r. 375: il profilo numerico si apre con `open("x")`. Una seconda esecuzione nella stessa cartella fallisce.
- r. 337-341: la cartella esistente è trattata in modo esplicito, quindi una fase iniziale interrotta non si riprende.
- r. 389-390: «phase incomplete: inspect summary/STOP, do not silently retry».
- Il protocollo `docs/contrastive_training_resume_20261202.md` non descrive un recupero. Le righe 9-35 non contengono una procedura per una fase interrotta.

## Perché non è «importante»
1. **Nessun effetto sul risultato scientifico.** Il rilievo stesso mostra che ogni via di ripetizione si ferma con un rifiuto o con STOP. Un run sbagliato non può continuare in silenzio. `run.py` r. 1829-1830 non sovrascrive il checkpoint quando c'è un errore numerico.
2. **Nessun job sprecato in più.** I rifiuti arrivano prima del training, nella validazione o al primo `open("x")`. Il costo è solo l'allocazione già persa per l'interruzione, e quella perdita non dipende dalla documentazione.
3. **Il recupero è già governato dalle regole registrate.** CLAUDE.md vieta il retry cieco. Una fase ripetuta, fino a circa 32,7 GPU-ore per braccio (8 h 10 × 4 GPU), uscirebbe dal tetto di 131 GPU-ore. Superare il budget di un passo richiede una decisione registrata. Quindi un recupero passa comunque da una nuova decisione e da una nuova release, anche se il protocollo non lo scrive.
4. **La condizione che rende possibile il recupero è già scritta.** La r. 35 del protocollo chiede di archiviare con SHA i due file della prima fase prima che la continuazione aggiorni `checkpoint.pt` e `summary.json`. Sono proprio il checkpoint a 5.000 e il summary che servono per una release nuova.
5. **La release eseguibile non esiste ancora.** Il piano ha `training_approved=false`. La r. 35 rimanda a un adattamento futuro della release. La frase sul recupero si può aggiungere lì senza un nuovo giro di review.

## Correzione proposta
Aggiungere una frase al protocollo o alla futura release: niente retry nella stessa cartella. Il recupero richiede una release nuova, in una cartella nuova, dai file archiviati della prima fase, con il suo costo e la decisione di Simone. Non blocca la review del candidato.

## Non verificato
Non ho rieseguito `resume_cases.py` del revisore. Non ho controllato il comportamento su CUDA o NCCL, né un'interruzione reale di SLURM.
