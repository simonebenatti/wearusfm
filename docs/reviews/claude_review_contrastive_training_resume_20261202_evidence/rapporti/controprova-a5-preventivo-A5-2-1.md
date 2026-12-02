# Controprova del rilievo A5-2 (lente dei fatti)

Esito: i fatti reggono. Gravità corretta: **minore**, non «importante».

## Fatti verificati (LETTI nel clone, candidato 4bef3160)
- `scripts/contrastive_run.py:227-258` `validate_resume`: per `stage == "training"` fissa `prior_step = 5000`. Vuole gli SHA di `checkpoint.pt` e `summary.json` uguali ai pin della release, `summary.steps == 5000`, `stopped == "max_steps"` e nessun `STOP`. Confermato.
- `run.py:1817-1818`: `save()` riscrive `checkpoint.pt` ogni `ckpt_every` (500). Inoltre le sei ricette hanno `keep_checkpoints = [5000, 19618]` (letto nelle sei ricette materializzate). Quindi nella continuazione il primo giro del ciclo (step 5000) chiama già `save(("checkpoint_step0005000.pt",))` e riscrive `checkpoint.pt` prima del warm-up. Il pin si rompe anche se il fallimento avviene al 5.001. Questo rafforza il rilievo.
- `run.py:1888`: `summary.json` si riscrive a ogni uscita ordinata (anche per limite di tempo o STOP).
- `contrastive_run.py:378`: il profilo `numeric_profile.resume19618.rank*.json` si apre con `"x"`. `ddp_resume.py:61`: la ricevuta `ddp_resume_warmup.step0005001.rank*.json` si apre con `"x"`; se esiste già, il guasto ferma tutti i rank. `run.py:1835-1836`: con `numerical_failure` il rank 0 scrive `STOP`. Confermato.
- `estimate.json`, `assumptions[4]`: «Excludes queueing, retries, extra checkouts ...». Il documento (righe 18-25) dà 85,26 attese e 131 richieste (1,5 volte la proiezione più 300 s per fase). Nessuna riserva per rilanci. Confermato.

## Perché la gravità scende a «minore»
- Il comportamento è voluto e sicuro: `validate_resume` ha docstring «An explicit pinned continuation, never an implicit retry» e `contrastive_run.py` alza «do not silently retry». Un secondo tentativo nella stessa cartella fallisce subito, prima di consumare GPU utili. Non c'è rischio di risultato scientifico sbagliato né di job sprecati.
- Le regole registrate (CLAUDE.md: «nessun retry cieco», superare il budget richiede una decisione registrata) impongono già una nuova decisione per qualunque rilancio. Una procedura scritta ora non eviterebbe quella decisione.
- La fonte del ripristino è già prevista: il protocollo (`docs/contrastive_training_resume_20261202.md`, riga 35) chiede di archiviare con SHA i due file della prima fase prima della continuazione. Manca solo la menzione esplicita del config e della nuova cartella.
- Resta utile una frase nel protocollo: in caso di fallimento della continuazione si ripristina in una nuova cartella dalle copie archiviate, con nuova release e decisione di spesa; e se il margine fra 85 e 131 è usabile. È un'aggiunta di chiarezza, non una condizione di correttezza.

## Non verificato
Nessun esperimento eseguito (non necessario: i fatti si leggono nel codice). Nulla su CUDA/NCCL.
