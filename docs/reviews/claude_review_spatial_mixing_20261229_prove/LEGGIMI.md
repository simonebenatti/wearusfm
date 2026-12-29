# Prove della review del candidato SPATIAL (Claude, 29/12/2026)

Review: `docs/reviews/claude_review_spatial_mixing_20261229.md`. Candidato: `origin/codex/spatial-mixing-20261227`,
commit `46f85e29163379c28ca14527ae01037c5ff2f8d9`, base `505a893ab550c30ed64b9d54cd64af8df9c0bd77`.

Tutto è stato eseguito sul Mac, su CPU (torch 2.14), con segnali sintetici e con i montaggi costruiti dal codice di ingest. Nessun
dato EMG reale, nessuna lettura di Leonardo, nessun job. Gli script leggono il candidato e la base da due copie di lavoro fuori
dal repository (`wt` e `wt_base` nei percorsi stampati): per rieseguirli vanno ricreate con `git worktree add --detach`.

| Cartella | Che cosa contiene |
|---|---|
| `claude/` | I controlli diretti di Claude: `verifica_claude.py` (matrice del filtro, sottogriglie, parità a coefficiente zero, fuga, soli canali sparsi, somma dei learning rate) e `deriva_gain.py` (dove arriva il coefficiente con AdamW e la schedule della ricetta, in funzione del rapporto fra media e deviazione del gradiente), con le uscite. `factcheck_bracciale_meta.md`: fonti raccolte sull'ordine dei canali del bracciale Meta, **non firmate** |
| `suite/` | Suite mirata di GPT rieseguita (375 superati); suite completa sul candidato in tre parti (4.352 superati, 1 fallito); rilancio a parte della funzione di test del caso fallito (tre varianti), sul candidato e sulla base |
| `revisori/esiti_workflow_leggibili.txt` | Tutti i 73 rilievi dei sei revisori automatici, i 73 esiti dei tre verificatori (54 confermati, 19 confermati in parte, 0 confutati) e i 7 rilievi nuovi dei verificatori. `leggi_esiti.py` è lo script che lo ha prodotto dal registro del workflow |
| `revisori/ordine/` | Ordine delle operazioni, attenuazione dell'effetto, famiglia raggiungibile, rumore dell'ottimizzatore, costo, GRABMyo |
| `revisori/maschere/` | Vicini disponibili sotto maschera, prove di fuga, scarto fra ingresso mascherato e completo, modelli giocattolo sugli incentivi |
| `revisori/geometria/` | Vicini su 26 varianti di montaggio, quote di finestre, montaggi virtuali, pesi ai bordi, risposta per passo dell'anello |
| `revisori/test/` | 42 versioni alterate del codice contro i test di GPT (`mutanti/`), 13 casi di test proposti (`test_lacune_spatial.py`) e la loro prova (`mutanti_lacune/`), impronte dei modelli senza filtro su base e candidato, conteggi (`conteggi_claude.out.txt`) |
| `revisori/parita/` | Ricetta, inizializzazione, primo passo, ottimizzatore, DDP con soli canali sparsi, incroci di checkpoint, lettori, appaiamento dei dati |
| `revisori/scienza/` | Differenze di MAE fra bracci già misurati (da risultati già pubblicati nel repository), espressività del filtro, leggibilità del contrasto dopo la GELU |
| `revisori/verifica_segnale/`, `verifica_struttura/`, `verifica_esperimento/` | Riesecuzioni e prove indipendenti dei tre verificatori (`rifatto_*`, `ri_*`, `r_*`, `v*`) |
| `rilettura/` | Riletture della bozza della review contro le prove, fatte da lettori indipendenti in sola lettura prima della pubblicazione: per ogni giro, affermazioni controllate e rilievi con riga, fonte e correzione proposta (`rilettura1_leggibile.txt`, `rilettura2_leggibile.txt`; `rilettura3_leggibile.txt` è il controllo finale, mirato alle parti riscritte dopo il secondo giro). I numeri di riga sono quelli della bozza di quel giro. `leggi_rilettura.py` è lo script che li ha prodotti dal registro del workflow |

Ogni cartella dei revisori ha un `RAPPORTO.md`. I rapporti sono testi dei revisori automatici: dove un verificatore li ha corretti
vale la correzione, riportata in `esiti_workflow_leggibili.txt` e già recepita nella review.

Nei percorsi stampati `<cartella-temporanea>` sta per la cartella temporanea della sessione di lavoro. Il file
`<cartella-temporanea>/decisioni_posemae.md` citato nelle riletture è una copia di `docs/decisioni.md` alla punta del ramo
`codex/pose-mae-20261221`: la voce del 21/12 (righe 7093-7109) è identica a quella del commit `b684ed12`.

Non sono state copiate: le copie del codice usate per le alterazioni, le uscite lunghe di `pytest --collect-only` (restano i
conteggi) e due copie di `config_49046.json`, uguali byte per byte al file di GPT.
