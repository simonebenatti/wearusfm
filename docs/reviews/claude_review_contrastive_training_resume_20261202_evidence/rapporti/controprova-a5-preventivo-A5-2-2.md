# Controprova del rilievo A5-2 (una continuazione fallita non si riprende)

Esito: i fatti reggono. La gravità «importante» no. Gravità corretta: **minore**.

## Fatti verificati (LETTI nel clone, HEAD 4bef3160)
- scripts/contrastive_run.py:227-258: validate_resume vuole i pin SHA di checkpoint.pt e summary.json, steps=5000, stopped=max_steps, nessun STOP. Dopo il passo 5.500 checkpoint.pt cambia: un secondo tentativo nella stessa cartella fallisce ai pin. Vero.
- scripts/contrastive_run.py:378: numeric_profile.resume19618.rank*.json si apre con "x". Vero.
- src/wearusfm/training/ddp_resume.py:61-66: la ricevuta ddp_resume_warmup.step0005001.rank*.json si apre con "x"; un OSError diventa failure e ferma tutti i rank. Vero.
- scripts/contrastive_run.py:388-389: una fase incompleta solleva "do not silently retry".
- estimate.json, assumptions[4]: "Excludes queueing, retries, ...". 131 = somma dei tetti. Vero.

## Perché la gravità è minore
1. Fail-closed, senza spreco. I controlli che bloccano un secondo tentativo (pin a 5.000, open "x") scattano all'avvio, prima del training. Un rilancio errato nella stessa cartella costa minuti, non GPU-ore. Nessun risultato scientifico può cambiare: il rischio è solo un rifiuto.
2. Il comportamento è quello voluto dalle regole registrate. CLAUDE.md vieta i retry ciechi e chiede una decisione registrata per superare un budget. Il codice lo dice ("An explicit pinned continuation, never an implicit retry"). Un rilancio richiederebbe comunque nuova release e decisione di spesa: il rilievo non trova un buco, chiede di scrivere prima una procedura che le regole già impongono caso per caso.
3. Il materiale di ripristino è già previsto. docs/contrastive_training_resume_20261202.md:35: "I due file della prima fase vanno archiviati con SHA prima che la continuazione aggiorni checkpoint.pt e summary.json". Manca la config nell'elenco, ma la ricetta si rigenera con prepare_recipes.py (impronte riprodotte da Claude oggi).
4. Il costo dei retry è escluso in modo dichiarato, non nascosto. Il preventivo non promette copertura dei fallimenti.
5. Riprendere da un checkpoint intermedio (es. 12.000) sarebbe un secondo punto di ripresa, con un nuovo backward neutro non coperto dal diagnostico: andrebbe rivisto comunque. Non è una correzione da fare prima della release.

## Residuo che resta valido (minore)
- Conviene aggiungere al protocollo una riga: in caso di fallimento della continuazione, nuova cartella ripristinata dalle copie archiviate a 5.000 (anche la config), nuova release, decisione di Simone sulla spesa; e dire se il margine fra atteso (85,26) e tetto (131) può coprire un rilancio. È una chiarezza procedurale, non un prerequisito.

## Non verificato
- Probabilità reale di un fallimento a metà continuazione (TIMEOUT, nodo) su Leonardo: richiede il cluster.
- Nessun test eseguito: la controprova si basa sulla lettura del codice e dei documenti.
