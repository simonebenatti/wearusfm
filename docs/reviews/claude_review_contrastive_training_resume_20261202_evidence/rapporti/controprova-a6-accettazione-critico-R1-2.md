# Controprova di R1 (a6) — accettazione del rilievo CN come deroga post hoc

Esito: **regge in parte. Gravità corretta: importante, non bloccante.**

## Che cosa ho fatto
Solo LETTO, nessun comando sul cluster, nessun file modificato nel clone.
- `git show faa4a8d7` nel clone: punto 2 e punto 3 citati dal revisore, testo confermato.
- `docs/decisioni.md` del candidato, righe 8319-8320 (20/11), 8399-8410 (21/11), voci del 02/12 (diff d7f62939..4bef3160).
- `docs/contrastive_training_resume_20261202.md` del candidato, righe 33-35.
- Review di Claude del 21/11, `claude_review_contrastive_targets_resume_science_20261121.md`, righe 432-465.

## Che cosa regge
1. Le citazioni del revisore sono esatte. Faa4a8d7 punto 3 vuole «ricevute complete e favorevoli» prima di presentare il costo dei training. Il rapporto 65035852 resta `FAILED_REQUIRES_REVIEW`.
2. Il 21/11 (decisioni.md riga 8405) è scritto: «nessun esito rilascia automaticamente i training».
3. La stessa review di Claude del 21/11 dice (riga ~458): «Per questa coorte qualsiasi regola nuova sarebbe post hoc e va dichiarata tale».
4. Il documento del candidato (riga 35) elenca come requisiti solo il verdetto di Claude, la decisione di spesa e un vincolo verificabile. Non chiede a Simone di accettare la spiegazione, né la dichiara post hoc.

## Che cosa lo indebolisce
1. **Non è una regola nata solo dopo i dati.** Il 21/11 Claude ha offerto a Simone due strade alternative: «Deroga dichiarata» o «Prova mirata» (review, righe 438-441). Il punto 4 fissava prima della misura il risultato «che giustifica tornare a discutere dei training lunghi»: gradienti locali identici al 545, scarto solo dopo la riduzione, tensori della ripresa riscaldata identici al continuo a 576. Simone ha scelto «Prova mirata». Il job 65366639 soddisfa proprio quei criteri (decisioni.md, voce 02/12). Quindi la prova mirata era la via prospettica che sostituiva la deroga, non un passo «necessario ma non sufficiente».
2. **Nessun rilascio automatico.** Il candidato ha `training_approved=false`. La release richiede comunque la decisione di Simone. Il rischio che si parta senza Simone è nullo: il problema è solo che cosa Simone firma.
3. **Nessun effetto su risultato scientifico, costo o rischio tecnico dei job.** È una questione di forma della decisione.

## Che cosa resta davvero post hoc
- Il «tornare a discutere» del 21/11 non è un nullaosta: faa4a8d7 punto 3 resta letteralmente non soddisfatto (ricevute non favorevoli).
- La prova copre CN, fork 544, codice del diagnostico. Estendere la conclusione a C0 e CR, al confine 5.000 e al nuovo codice `neutral_backward_v1` di produzione è una regola nuova, scritta dopo i dati.

## Gravità
Non «bloccante»: non cambia il risultato, non spreca job, e non viola un’autorizzazione perché nulla parte senza Simone. È però una lacuna concreta sulle regole registrate (memoria del progetto: «rinunciare a un passo registrato è una deroga da dichiarare»), da chiudere prima della release: **importante**.

## Correzione proposta
Nella domanda di spesa a Simone, aggiungere una frase esplicita e registrarla in `decisioni.md`: il rapporto 65035852 resta FAILED; si accetta come spiegato dal job 65366639 secondo i criteri del 21/11; l’estensione a C0/CR, al confine 5.000 e al codice di produzione è una regola post hoc. Può essere la stessa domanda della spesa, purché la parte di deroga sia nominata. Correggere di conseguenza la riga 35 del protocollo.

## Non verificato
Nulla di numerico: la controprova è documentale.
