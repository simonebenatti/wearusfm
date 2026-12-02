# Controprova del rilievo A3-1

Rilievo: «Il controllo del confine e il fallimento del backward preparatorio non sono protetti da nessun test» (dichiarato importante).
Candidato `4bef3160`. Nessun comando di rete, nessun invio, nessuna scrittura nel clone. Non ho eseguito test: ho LETTO codice e rapporto A3.

## Esito

Il fatto regge: nessun test del candidato fa scattare il confronto `before != after` (`ddp_resume.py` righe 63-64)
né il ramo di fallimento del backward preparatorio (righe 48 e 51 del rapporto; in codice `failure, _ = backward(isolated)`, riga 48).
Il controllo negativo del test (`test_contrastive_training_warmup.py` righe 68-77, 119-124) copre solo la ricevuta già esistente.
Le conseguenze però sono minori. Gravità corretta: **minore**, non importante.

## Perché la gravità scende

1. **Il codice che girerà è quello rivisto e funziona.** Lo stesso revisore ha ESEGUITO `iniezione_confine.py`: 7 perturbazioni su 7 rilevate,
   RNG Python, NumPy e Torch ripristinati (rapporto A3, sezione 4, ultimo paragrafo). Il rilievo riguarda solo una regressione futura.
   La release si congela per SHA e ogni modifica futura di `ddp_resume.py` passa da review. Per i sei job proposti non cambia
   risultato scientifico, costo o rischio.
2. **Il comportamento che il confine protegge è già coperto end-to-end, per tutto ciò che è osservabile su CPU.** Il test Gloo confronta
   14 chiavi scientifiche dei checkpoint a 3 e 4 con il continuo (righe 104-115). Le mutazioni che rompono davvero la neutralità
   (D03 RNG torch, D05 niente deepcopy, D06/D07 niente zero_grad, R04 runtime vivo) sono uccise (rapporto A3, sezione 4).
   Le mutazioni D09-D14 tolgono solo il secondo strato di difesa, non la neutralità.
3. **D22 (fallimento del backward preparatorio ignorato) è coperto dal backward vero subito dopo.** LETTO `run.py` 1642-1661: dopo
   `prepare_reducer` il trainer chiama `_accumulate_terms` sugli stessi `micros`, con gli stessi parametri e uno stato contrastivo
   identico alla copia isolata. LETTO `run.py` 731-816: i motivi d'arresto (componenti diverse, nessun target, conteggi, perdita non finita,
   chiavi diverse) sono decisi insieme dai processi e restituiti **prima** del backward del micro-batch. Lo stesso fallimento si ripresenta
   quindi nella chiamata vera, che ferma il run (`numerical_failure`, riga 1657-1660) prima di qualsiasi aggiornamento.
   Un fallimento ignorato non produce un update sbagliato.
4. **La ricevuta conserva le impronte `before` e `after` per ogni rank** (righe 65-69). Una regressione del solo confronto (D09) resterebbe
   visibile alla raccolta confrontando le due impronte delle quattro ricevute. Non lo è per D11-D14 (componenti omesse da entrambe).

## Che cosa resta vero

- Sul cluster il confine è l'unica difesa per l'RNG CUDA (D04 invisibile su CPU). Ma serve una doppia regressione (ripristino CUDA rotto
  E confronto rotto) per un danno silenzioso; col codice attuale entrambi ci sono (letto righe 21, 58-59, 62-64).
- Il protocollo (`docs/contrastive_training_resume_20261202.md` riga 35) prevede un nuovo adattamento del validatore prima della release
  eseguibile: il codice cambierà ancora, ma in `scripts/contrastive_run.py`, non in `ddp_resume.py`.

## Correzione proposta

Utile ma non da richiedere prima della release: un test unitario di `prepare_reducer` (un processo Gloo, oggetti stub, come
`iniezione_confine.py`) che perturbi ogni componente e simuli un backward che fallisce. In alternativa, alla raccolta del 5.001 controllare
che `before == after` e `failure == null` nelle quattro ricevute.

## Non verificato

Nulla di CUDA/NCCL. Non ho rieseguito le mutazioni né l'iniezione: uso i risultati ESEGUITI dal revisore A3.
Il punto 3 presuppone che la chiamata vera ripeta lo stesso esito: in bf16 su CUDA un caso limite di perdita appena finita potrebbe
differire fra le due chiamate; anche allora il run si ferma o aggiorna con una perdita finita, senza danno al confine.
