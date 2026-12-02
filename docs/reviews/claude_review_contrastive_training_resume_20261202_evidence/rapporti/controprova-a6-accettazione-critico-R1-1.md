# Controprova di R1 (a6, accettazione): regge in parte, gravità corretta «importante»

Tutto LETTO, niente eseguito oltre a grep/sed sulle fonti. Nessuna scrittura nel clone o nei worktree.

## Che cosa regge (fatti confermati riga per riga)
- `docs/reviews/contrastive_common_diagnostics_science_20261119.md` (commit faa4a8d7), riga 49: «Una violazione mantiene il blocco. Un eccesso ripetibile continuo/reload, con reload concordi, richiede localizzazione prima di promuovere il profilo.» Riga 50: «Con ricevute complete e favorevoli, presentare il costo dei tre training». Citazioni del revisore esatte.
- `docs/decisioni.md` (clone, candidato): la voce del 20/11 (firma «Sì, firmo entrambi») contiene «Se i due reload concordano e il continuo eccede il limite, la fase si ferma. Localizzare…». La voce del 21/11 chiude con «nessun esito rilascia automaticamente i training». La domanda era «Prova mirata o deroga firmata prima dei training lunghi?». Citazioni esatte.
- Il rapporto storico del job 65035852 resta `FAILED_REQUIRES_REVIEW`: la condizione «ricevute complete e favorevoli» (punto 3) non è soddisfatta alla lettera. Il candidato lo ammette («La proposta è riconoscere quel singolo rilievo come spiegato», protocollo riga ~33).
- Il protocollo del candidato (riga ~35) chiede per la release solo «il verdetto di Claude su questo diff, la decisione di spesa di Simone e un vincolo verificabile». La voce di decisioni.md del 02/12 «candidato di produzione» parla solo di «rilascio del budget». Nessuna domanda esplicita a Simone sull'accettazione del rilievo FAILED. Questo è il nucleo del rilievo e regge.

## Che cosa non regge (confutazione parziale)
- «Deroga post hoc» è una caratterizzazione inesatta. Nella review di Claude del 21/11 (`docs/reviews/claude_review_contrastive_targets_resume_science_20261121.md`, righe 437-446) le due strade offerte a Simone erano: «Deroga dichiarata» oppure «Prova mirata. Si attua il limite». Il punto 4 dice che cosa «giustifica tornare a discutere dei training lunghi»: «Con la prova: gradienti locali identici… tensori… identici a quelli del continuo. Con la deroga: la tua firma». Simone ha scelto «Prova mirata», cioè la strada che attua la regola invece di derogarla.
- I criteri di `SUPPORTED` erano fissati prima della misura (decisioni.md 21/11, «Esiti discriminanti»: «Recupero completo insieme alla localizzazione sostiene la sufficienza della preparazione dello stato distribuito per questo fork»). La lettura «spiegato» non nasce dopo i dati.
- Il candidato non rilascia nulla: `training_approved=false` e serve comunque una decisione di Simone. Non c'è rilascio automatico.

## Che cosa resta post hoc davvero
- Il passaggio dalla sufficienza «per questo fork» (CN, 544, codice del diagnostico) a una regola di produzione per tre bracci al confine 5.000, e il superamento del punto 3 («ricevute favorevoli») mentre il rapporto resta FAILED. Questo è un atto nuovo che nessuna regola firmata copre; spetta a Simone, non al verdetto di Claude.

## Gravità corretta: importante (non bloccante per il diff)
Il codice e il piano non violano regole: il gate resta chiuso. Il rischio è procedurale: una «decisione di spesa» potrebbe essere letta come accettazione implicita. Correzione: la domanda a Simone, prima della release, nomina esplicitamente l'accettazione («il rilievo CN del 65035852 resta FAILED, è considerato localizzato dal 65366639, i tre training usano `neutral_backward_v1`») e la si registra in decisioni.md insieme alla spesa. Non serve marcarla come «deroga post hoc», basta che sia esplicita e distinta dalla spesa.

Non verificato: nulla richiede CUDA in questo rilievo.
