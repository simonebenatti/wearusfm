# Controprova del rilievo A3-1 (lente dei fatti)

Esito: il fatto regge. Gravità corretta: **minore** (non «importante").

## Che cosa ho controllato

LETTO, `src/wearusfm/training/ddp_resume.py` al candidato 4bef3160:
- riga 48: `failure, _ = backward(isolated)`; riga 63-64: `if not before["grad_none"] or before != after: failure = ...`.
- Il rilievo cita «riga 51» per il fallimento del backward: la riga giusta è 48 (la 50 è `opt.zero_grad`). Imprecisione di posizione, non di sostanza.

LETTO, tutti i test che nominano il modulo (`grep -rln "ddp_resume\|prepare_reducer" tests`): solo
`tests/cpu/test_contrastive_training_warmup.py` e `tests/cpu/test_contrastive_run.py`.
- `test_contrastive_run.py` righe 182-192 usa solo la stringa della politica (`ddp_resume_policy`), non chiama `prepare_reducer`.
- `test_contrastive_training_warmup.py`: l'unico caso negativo (righe 69-77, 121-124) è la ricevuta già presente sul rank 2. Il caso positivo (riga 103) controlla `before == after` nella ricevuta, che è vero comunque in assenza di perturbazioni: non distingue un confronto tolto.
- Nessun test inietta una perturbazione del confine né un `backward` che restituisce un fallimento.

LETTO, `agents/a3-test-gloo-e-mutazioni/mutazioni.py` righe 25-38 e `mutazioni.json`: le mutazioni D09, D10, D11, D12, D13, D14, D15, D22 sono sostituzioni testuali corrette del codice indicato e risultano tutte `SURVIVED`, «22 passed». Non ho rieseguito le mutazioni (carico del Mac); il ragionamento sul test conferma comunque che non possono essere uccise: nessun test porta il codice nei due rami.

## Perché la gravità scende a «minore»

- Il codice attuale è corretto: il revisore stesso ha ESEGUITO l'iniezione (7 perturbazioni rilevate su 7, RNG ripristinati). Il rilievo non trova un errore, ma una lacuna di copertura.
- Il codice della campagna si congela al commit della release: una «regressione futura» non può toccare i sei job di questo preventivo.
- Il test proposto girerebbe su CPU/Gloo: non coprirebbe comunque il ramo CUDA dell'RNG (`rng_torch_device`), che è la parte citata come «unica difesa». Il test non riduce il rischio sul cluster.
- Quindi non cambia l'esito scientifico né spreca job: rientra in «imprecisione/lacuna che non cambia l'esito». Utile aggiungerlo nel prossimo giro, senza bloccare la release (coerente con la richiesta di Simone di non moltiplicare i giri di review).

## Correzione suggerita (non bloccante)
Un test unitario di `prepare_reducer` in un processo Gloo con stub: un `backward` che muta ciascuna componente del confine e uno che restituisce un fallimento; verificare il messaggio `rank 0: ...`. Lo script `iniezione_confine.py` del revisore A3 è già quasi questo test.

Non verificato: comportamento su CUDA/NCCL.
