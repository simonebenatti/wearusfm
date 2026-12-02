# Controprova del rilievo I-1 (revisore a1)

Rilievo: il test CPU `tests/cpu/test_contrastive_training_warmup.py` non verifica che il backward preparatorio cambi la disposizione dei bucket DDP. Gravità dichiarata: importante.

Esito: il fatto regge. La gravità va abbassata a **minore**.

## Che cosa ho fatto

Solo LETTURA, nessun test rieseguito:
- il rapporto `reports/a1-backward-neutro.md`;
- il test (124 righe);
- `src/wearusfm/training/ddp_resume.py` (75 righe);
- `run.py`: `_ddp_wrap` alle righe 430-438 e il punto di chiamata alle righe 1641-1648;
- `docs/contrastive_training_resume_20261202.md`, righe 16 e 29;
- lo script `agents/a1-backward-neutro/tools/exp_buckets_a1.py` e `tools/mutations.txt`.

## Il fatto è vero

- Il test conta i backward con un hook su `anchor_heads.rms.bias`. Poi confronta checkpoint, metriche e ricevute con il continuo. Nessuna asserzione riguarda i bucket. (LETTO: test, righe 31-45 e 85-124.)
- In `mutations.txt` la riga 19 dice: «M19_warmup_uses_eval_mode SOPRAVVIVE». (LETTO.)

## Perché non è «importante»

1. **Per questo candidato la lacuna è già chiusa.** L'esperimento di a1 gira su `trainer.train` del candidato, con la vera `prepare_reducer`. Dà `caldo: True`, `freddo: False`. Il codice da rilasciare, quindi, fa ciò che deve fare sulla CPU. Il test mancante protegge solo da regressioni future. Il codice viene congelato in un checkout per la release.
2. **Il test proposto non osserverebbe la configurazione di produzione.** `_ddp_wrap` (run.py, righe 437-438) usa il `bucket_cap_mb` predefinito di 25 MB. Su un modello di test così piccolo la disposizione diventa osservabile solo se si sostituisce il wrapper con `bucket_cap_mb=0.02` e un comm hook, come fa `exp_buckets_a1.py`, righe 18-28. Il test proverebbe un'altra configurazione DDP. Dipenderebbe inoltre da dettagli interni di DDP che possono cambiare fra torch 2.14 (Mac) e 2.2 (cluster). Quello che conta, cioè la ricostruzione su CUDA/NCCL con bf16 e 25 MB, resta fuori da qualunque test CPU.
3. **Il risultato scientifico non cambia.** Ammettiamo che a 5.001 la ricostruzione non avvenga. Si torna alla situazione senza preparatorio: la prima riduzione dopo la ripresa avviene con un raggruppamento diverso. Il diagnostico ha misurato l'effetto: scarti dell'ordine dell'1% su quattro primi momenti di Adam del proiettore. È arrotondamento nella riduzione, non un errore di traiettoria. I training veri, inoltre, non hanno un continuo fino a 19.618 con cui confrontarsi: lo dice il documento alla riga 16. Costo e rischio dei job restano gli stessi, perché il preparatorio costa un backward in entrambi i casi.
4. **Il controllo che conta è un altro.** Serve l'attestazione su CUDA al 5.001, che è il rilievo I-2 dello stesso revisore. Il documento (riga 16) lo ammette: «La prima applicazione del nuovo codice su CUDA al confine 5.000 rimane da osservare». Un test CPU sui bucket non sostituisce quella prova.
5. **M19 è una regressione poco realistica.** Il preparatorio chiama la stessa closure `backward` del passo vero (run.py, riga 1648). Per passare in eval mode servirebbe una modifica esplicita. Inoltre il passaggio a eval non toglie parametri dal grafo, quindi la ricostruzione dei bucket avverrebbe probabilmente comunque. Questo punto è DEDOTTO, non eseguito.

## Gravità corretta

**Minore.** È una lacuna di copertura contro regressioni future. Non ha effetto sul risultato scientifico, sul costo o sul rischio dei sei job di questo candidato, e l'esperimento di a1 la chiude già per il codice da rilasciare. Si può aggiungere un test come quello di a1, con il wrapper sostituito e il controllo negativo, senza bloccare la release. La priorità va a I-2.

## Non verificato

- Non ho rieseguito `exp_buckets_a1.py` né la suite delle mutazioni: mi baso sulle uscite riportate da a1.
- Non ho verificato che M19 lasci intatta la ricostruzione dei bucket.
- Il comportamento su CUDA/NCCL non è verificabile qui.
