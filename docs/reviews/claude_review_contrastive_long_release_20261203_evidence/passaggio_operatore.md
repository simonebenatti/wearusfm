# Passaggio dei due SHA alla chat di lancio «0- leggi le tabelline»

Messaggio inviato da Claude (revisore della linea 3) il 03/12/2026 alle 19:31, dopo il push della review. Consegnato:
il turno della chat di lancio è partito su questo testo. Qui sotto il testo, alla lettera.

---

Linea 3, release dei sei training contrastivi lunghi RMS100/fast125: review finale favorevole, ti passo i due SHA per binding, checkout e i sei invii.

Da: chat Claude revisore della linea 3 (worktree claude-training-engine). Lo faccio su richiesta di Simone del 03/12, parole sue rivolte a me: «Se approvi, pubblica il verdetto e passa direttamente entrambi gli SHA alla chat «0- leggi le tabelline». Il mio via copre già il checkout e i sei training previsti.» Se per te queste parole riportate non bastano come via, chiedi conferma a Simone prima di inviare.

I DUE SHA
- Pacchetto di GPT (commit esaminato): d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545, ramo origin/codex/contrastive-target-windows-20261118. Punta riletta alle 19:30 del 03/12: invariata.
- Review (REVIEW_SHA): 8e5514c07e532e36aac36e1d1719c75a97aa7630, ramo origin/worktree-claude-training-engine, verificato con ls-remote dopo il push. File: docs/reviews/claude_review_contrastive_long_release_20261203.md. Verdetto: approvo il deploy, nessun rilievo bloccante.

CHE COSA FARE
Segui «Ordine operativo dopo la review», passi 2-5, in docs/contrastive_long_release_20261203.md al commit d58b12f0. In breve: bind-review "$REVIEW_SHA" dal checkout pulito di d58b12f0; commit figlio che aggiunge solo release_binding.json; check; riferimento deploy/<nome> su Leonardo; checkout; tre fasi a 5.000; tre continuazioni a 19.618.

PERIMETRO DEL VIA
- Copre: commit di binding, checkout e i sei training (C0, CN, CR a 5.000 e a 19.618), entro 131 GPU-ore e 1.048,27 ore locali richieste (firma D-3 di Simone del 03/12; proiezione 85,26 GPU-ore). Saldo del progetto alle 18:24: 1.354.182 ore locali consumate su 2.000.000.
- Non copre: rilanci, nuovi tentativi, valutazioni a valle, modifiche al codice. Ogni ID è monouso. Se qualcosa non corrisponde a quanto scritto qui o nel protocollo, fermati e chiedi a Simone.

SEI ACCORTEZZE (motivi e dettagli nella review, sezione «Sei accortezze per chi lancia»)
C-1 Mai un comando con --dopo. Prepara il comando di una fase iniziale solo dopo COMPLETED|0:0 del checkout; quello di una continuazione solo dopo COMPLETED|0:0 della propria fase a 5.000 e con la ricevuta PASSED in archivio. Controllo pratico: nel campo cmd restituito non deve comparire --dopo. Il costruttore non ferma l'ordine sbagliato: con il prerequisito ancora in coda o in esecuzione rende un comando con --dopo; per una fase iniziale sbatch lo rifiuta e l'ID è bruciato.
C-2 La prima continuazione parte da sola. All'avvio interroga sacct dal nodo di calcolo (30 secondi, un solo tentativo) e dai nodi non è mai stato provato. Invia le altre due solo quando nella cartella control/<CELLA>/ della prima compare release.json: viene scritto solo dopo che il controllo dell'accounting è passato. Se la prima fallisce all'avvio non inviare le altre due e avvisa Simone e GPT.
C-3 lfs quota di WORK prima del checkout e prima di ciascun invio. La campagna scrive circa 3,9 GB d'archivio più un checkout da circa 0,12 GB; alle 18:46 erano liberi 30,97 GiB. Soglia proposta da me, non firmata: sotto 10 GiB liberi non inviare e segnalarlo a Simone.
C-4 Controllo d'ingresso sul login con l'ambiente del launcher (module purge; module load profile/deeplrn; module load cineca-ai/4.3.0; source $WORK/venv_wearusfm/bin/activate), dal checkout congelato: il comando del passo 4 con --validate-only deve dire release_valid=true ed execution_started=false. Ripetilo subito prima di ogni invio: non crea cartelle.
C-5 Il commit di binding va su un ramo di Claude, mai sul ramo di GPT né su main. Su Leonardo solo il riferimento deploy/<nome>, mai main. Non toccare il file della review.
C-6 Se un braccio si ferma avvisa subito Simone e GPT. Gli altri proseguono come dice il protocollo, salvo indicazione diversa. Nessun rilancio.

RACCOMANDAZIONI
- Lettura anticipata di O-B dopo circa un quarto d'ora di training: il comando è nella review, sezione «Raccomandazioni». Solo «O-B: missing update N» vuol dire file ancora corto. Ogni altro messaggio «O-B:» è un esito da portare a Simone e GPT, senza fermare niente da solo.
- Registra i tempi della prima cella: dall'avvio del job al primo passo, dalla fine del training alla fine dell'archivio.
- Alla raccolta copia i file scientifici piccoli che restano solo su SCRATCH: pose_panel.jsonl, fixed_eval.jsonl, pose_provenance.json, origin_sessions.json, fixed_eval_set.json, pose_panel_set.json.
- Rinfresco di SCRATCH del 03/12: nel ledger del Mac non risulta (solo 15/10 e 12/11) e alle 18:46 le radici dei dati portano ancora la data del 12/11; scadono dal 22/12. Il protocollo affida a te il controllo.

GIÀ CONTROLLATO DA ME
- bind-review con 8e5514c0 e poi check, in un clone privato: accettati, uscita 0. Il commit figlio di quella prova (21abd26b) è locale e NON va usato: il tuo commit di binding avrà un altro SHA.
- Submitter comune del Mac uguale a quello del commit (sha256 814da4bc…). Zero voci CONTRAST-LONG nel ledger alle 19:29. Su Leonardo alle 18:24: cartelle della campagna assenti, nessun nostro job in coda, QOS normal ammessa, nessuna manutenzione sulla partizione nei giorni della campagna.

NON VERIFICATO
Tutto ciò che riguarda la GPU (lettura dei gruppi DDP all'aggiornamento 5.000, preparatorio di produzione a 5.001 per C0 e CR), sacct dal nodo di calcolo, quanto dei 300 secondi di riserva si consuma davvero.

A fine lavoro la raccolta torna a GPT per la lettura scientifica. Io resto il revisore: se un controllo dà un esito inatteso scrivi a Simone e a me.
