# Attesa del job di copia, 12/12/2026

Prove della voce di registro del 12/12 («Storage: job di copia 66835079 ancora in coda dopo 11 ore…»). Campagna
`infra_storage_20261210`; firma dell'11/12 in `docs/decisioni.md`; piano in `../LEGGIMI.md`. Su Leonardo solo letture; le
letture grezze restano fuori dal repo (`~/wearusfm_local/logs/` e `~/wearusfm_local/scratch_plan_20261210/`).

## File

| File | Che cos'è |
|---|---|
| `esito_copia_66835079_20261212_0706.txt` | lettura dell'esito con `strumenti/esito_copia_remoto.sh`, 07:05:55 (copia testuale) |
| `job_66835079_stato_20261212_0706.txt` | `scontrol show job` e `squeue` del job, `sinfo` dei nodi seriali, 07:06:01 (copia testuale) |
| `nodi_e_coda_seriale_20261212_0707.txt` | nodi e partizioni, coda di `lrd_all_serial` per motivo, messaggio del giorno (filtrata) |
| `partizioni_e_code_20261212_0707.txt` | configurazione delle partizioni, QoS dell'account, priorità del job (filtrata) |
| `job_senza_gpu_su_boost_20261212_0709.txt` | risorse, stato e durata del job senza GPU 66191620 di questo progetto; strumenti sul login |
| `avvisi_cineca_20261212.txt` | avvisi pubblici CINECA che nominano Leonardo, riletti alle 07:53 |
| `attesa_notte_20261211_12.txt` | righe e stato finale del controllo della notte (`scripts/leonardo_watch.py`) |
| `attesa_20261212.txt` | righe di `aspetta_esito_job.py`: avvio delle 07:12:40, certificato scaduto, riavvii delle 07:29:37, 07:36:55 e 07:49:30 |
| `connessione_condivisa_20261212.txt` | `ssh -O check leonardo` sul Mac alle 07:30:06: nessuna connessione condivisa aperta |
| `prova_aspetta_esito_20261212.txt` | prova dell'attesa senza Leonardo: 39 casi, 39 come attesi |
| `prova_controlla_esito_20261212.txt` | prova del controllo dell'esito: 41 casi, 41 come attesi |
| `verifica_attesa_20261212.json` | primo giro: rapporti degli otto verificatori in sola lettura (sulla prima bozza), con i conteggi |
| `rilettura_20261212.json` | secondo giro: rapporti dei quattro lettori in sola lettura (sulla bozza corretta), con i conteggi |
| `strumenti/` | gli strumenti usati, il wrapper ssh e l'esito del 06/11 che il controllo confronta |

## Come leggere la sezione `@@VOCI` dell'esito

Per ogni voce lo strumento scrive una riga `VOCE|<percorso>|<tipo>|<destinazione del link>` e poi una riga `ACCANTO|…` per
**ogni** percorso di `$WORK` il cui nome comincia come quello della voce (`ls -d <voce>*`): la voce stessa e, se ci fosse, la
copia provvisoria `<voce>.__copia_work_20261210`. Il 12/12 alle 07:05:55 ci sono 9 righe `VOCE`, tutte link verso `$SCRATCH`,
e 9 righe `ACCANTO`, che sono i nove link stessi: accanto ai link non c'è nessuna copia provvisoria.

## Strumenti

- `aspetta_esito_job.py <job> <file di uscita> [--ogni MINUTI] [--scadenza …]`: aspetta la fine del job. A ogni giro rilegge
  dall'agente la scadenza del certificato ssh; senza un certificato che accetta non tenta nessun login; con un certificato
  valido fa una sola lettura `sacct` con `sshl.sh`. Non agisce sui job. Codici: 0 job finito (in qualunque stato), 3
  scadenza, 4 chiave dell'host, 5 cinque errori ssh di fila, 6 dodici letture senza il job, 2 uso non valido, 1 errore non
  previsto (eccezione), 10 solo nelle prove (`--giri`). I suoi limiti sono scritti in testa al file.
- `esito_copia_remoto.sh`: lettura dell'esito sul nodo di login, in sola lettura; non legge nulla su `$SCRATCH`.
- `controlla_esito_copia.py <esito> <ID logico> <job> <script> <dry-run dell'11/12> <esito del 06/11>`: i controlli sul Mac
  fissati dal punto 7 della firma, più quelli di coerenza fra log, ricevute, elenchi e stato delle voci. Non ha ancora visto
  un log vero: all'esito decide il testo firmato, e il log lo leggo anch'io. In tre punti è più severo della firma (scritti
  in testa al file): un suo fallimento va guardato, non vale da solo come esito. Codici: 0, 1 (almeno un controllo fallito),
  2 (argomenti o file mancanti).
- `prova_aspetta_esito.py` gira da qualunque cartella. `prova_controlla_esito.py` va lanciata dalla radice del worktree, perché
  legge lo script e il `dry-run` con percorsi relativi: `python3 results/infra/scratch_plan_20261210/attesa_20261212/strumenti/prova_controlla_esito.py`.
- `outcome_october_20261106.log`: esito dello spostamento del 06/11 (job 63695632), con gli elenchi sha256 di `passo6`
  (sha256 del file: `b220d2415f8840c16b10d30db84d9057426e8bcbc9c4582b8aa46d20f05cfe80`).

## Primo giro di verifica del 12/12 (sulla prima bozza) e che cosa è cambiato dopo

Otto verificatori (`fact-checker`, nessun comando) sulla prima bozza della voce e sulla prima versione degli strumenti: 160
controlli, 115 confermati, 40 dubbi, 5 errori. I rapporti interi sono in `verifica_attesa_20261212.json`.

| Verificatore | Controlli | OK | Dubbi | Errori |
|---|---|---|---|---|
| `stato` (numeri della voce contro le letture) | 33 | 24 | 8 | 1 |
| `firma` (voce contro il testo firmato) | 9 | 6 | 3 | 0 |
| `alternativa` (lo script su un'altra partizione) | 31 | 24 | 6 | 1 |
| `comparatore` (controllo dell'esito) | 29 | 24 | 4 | 1 |
| `attesa` (strumento dell'attesa) | 18 | 9 | 7 | 2 |
| `pulizia` (contenuto dei file da pubblicare) | 16 | 15 | 1 | 0 |
| `cineca` (avvisi e documentazione pubblica) | 5 | 3 | 2 | 0 |
| `critico` (rischi e cose mancanti) | 19 | 10 | 9 | 0 |

**I cinque errori, tutti corretti.**

1. `stato` 26: la bozza diceva «giro vero alle 07:11»; l'avvio è delle 07:12:40 (`attesa_20261212.txt`).
2. `alternativa` E4 (lo stesso fatto è nel dubbio `critico` e1): la bozza diceva che l'autotest proverebbe `lfs` sui nodi di
   calcolo. Non è vero: in prova quota e coda sono finte (`restore_scratch_to_work.sbatch`, righe 229 e 238-254). Se `lfs` o
   `squeue` non rispondono il job si ferma prima di copiare, con codice 1 (riga 508) o 3 (riga 499).
3. `attesa` 7a: accanto allo strumento mancava il wrapper `sshl.sh`. Ora è in `strumenti/`, e senza wrapper lo strumento
   esce subito con codice 2.
4. `attesa` 5b: un job assente da `sacct` lasciava l'attesa senza fine. Ora dopo 12 letture di fila esce con codice 6, e
   senza `--scadenza` valgono 24 ore.
5. `comparatore` C29: accanto alla prova mancava l'esito del 06/11. Ora è in `strumenti/`.

**I dubbi.**

- `stato` 4 e `critico` e3 (copie accanto ai link): spiegato qui sopra il formato delle righe `ACCANTO`.
- `stato` 10: «ultima attività» è diventato «ultima volta occupati (`LastBusyTime`)».
- `stato` 17 e `critico` e2 (prenotazioni): la sezione resta omessa perché nomina altri gruppi; la copia filtrata ora scrive
  quante righe della sezione nominano nodi di login: 0.
- `stato` 21: dell'uscita del controllo della notte è scritto solo l'ultimo giro (07:05:22); la voce dice «dopo il giro».
- `stato` 28: aggiunta la lettura `connessione_condivisa_20261212.txt`.
- `stato` 29: «certificato scaduto alle 07:22» ora è provato dalla riga delle 07:22:42 di `attesa_20261212.txt`.
- `stato` 30: «1 job su 8»: il tetto è il punto 3 della firma, citato nella voce (qui e nella bozza avevo scritto «punto
  5»: errore trovato dal secondo giro, vedi sotto).
- `stato` 32: «riguarda tutte le linee» riscritto: 86 script di `scripts/slurm/` nominano la partizione (`grep -l`).
- `firma` 3: che cancellare il job in coda sia fuori dalla firma è scritto come lettura mia del punto 10.
- `firma` 6: «Prossimi passi» riscritto con le condizioni firmate (punti 7, 8 e 9), senza la parola «invariati».
- `firma` 7b e `critico` c1: aggiunta la scadenza del 15/12 per `finetune15_20261105`, con la sua condizione.
- `alternativa` A2, A5, B3, E2, F5 e `cineca` 5: `TMPDIR`, aree montate, `squeue` dai nodi, precedenza di `--partition`, QoS
  applicata e contabilità di un job senza GPU sono nella voce come NON verificati.
- `alternativa` E5: del job 66191620 la lettura dà risorse (1 core, 2 GB), stato e durata (5 secondi). Che sia passato su
  `boost_usr_prod` con la QoS `boost_qos_dbg` e un limite di 5 minuti è scritto nella voce del 04/12 di `docs/decisioni.md`
  sul ramo `worktree-claude-training-engine` (commit `9cd11feb`, riga 5692); su questo ramo quella voce non c'è.
- `comparatore` C04: il controllo confronta i 40 caratteri del commit con la riga «commit atteso» del log; il comando
  inviato è in `../riapertura_20261211/comando_invio_a1_20261211.txt`.
- `comparatore` C23: se il confronto con gli elenchi del 06/11 fallisse per una differenza di formato, vale la riga dello
  script «sorgente: identica al manifest storico» e il confronto lo rifaccio a mano.
- `comparatore` C24: `audit.json` sta nella radice di `contrastive_targets_20261118` (ramo della campagna della linea 3,
  commit `08f92811`: `results/infra/contrastive_targets_20261118/audit_handoff_20261120/submission_plan.json`, riga 84).
- `comparatore` C25: per le cinque voci senza byte fissati il controllo pretende gli stessi byte del `dry-run` dell'11/12. Un
  falso fallimento è possibile se una cartella cambia: è voluto, se cambia lo voglio sapere.
- `attesa` 1d: il margine di 90 secondi non è una garanzia stretta; scritto nello strumento.
- `attesa` 1e: una connessione condivisa già aperta verrebbe riusata (non è un login); il 12/12 non ce n'è.
- `attesa` 3b: le opzioni di prova sono segnate «SOLO PROVA» e la prima riga del file di uscita dice in che modo gira.
- `attesa` 4b: l'ultima riga di un errore ssh può nominare l'host: tagliata a 200 caratteri; il file sta fuori dal repo e la
  copia passa dal controllo del contenuto.
- `attesa` 5c: codici distinti (4 chiave dell'host, 5 errori ssh, 6 job assente); alla scadenza c'è ancora un giro.
- `attesa` 6c: prova estesa da 16 a 26 casi (scadenza non leggibile, margine, `COMPLETING`, `TIMEOUT`, ripresa dopo il
  rinnovo, wrapper mancante, file di uscita senza chiavi). Non provati senza Leonardo: `ssh-add -L` e il wrapper veri (li
  prova l'avvio vero) e una risposta che non arriva entro 120 secondi.
- `attesa` 7b: cinque errori ssh di fila fermano l'attesa (codice 5): è voluto, la sessione viene avvisata quando esce.
- `pulizia`: tolti da `avvisi_cineca_20261212.txt` i quattro avvisi che nominano altri sistemi; restano i due su Leonardo.
- `cineca` 4: l'indirizzo dell'help desk non è leggibile nella pagina; quello pubblico dell'assistenza è nel messaggio del giorno.
- `critico` a3: nella voce, che cosa faccio con un esito diverso da 0 e con una copia parziale.
- `critico` a4: durante la copia la quota non viene riletta: è un rischio dello script firmato, già scritto nel piano.
- `critico` b2: prima dello scambio del gruppo 2 la firma chiede una riga nel registro; la stessa riga prima del gruppo 1 è
  un impegno mio. I tre effetti sul codice delle altre linee sono nel registro dal 10/12 (sezione 2, «i checkpoint dei
  training sono quasi tutti copie uniche»).
- `critico` d1 e d2: costi, che cosa si perde, che cosa serve da Simone e la decisione 3 sono nel messaggio per Simone e,
  in breve, nella voce.

Il verificatore `comparatore` ha letto la prima versione del controllo. Dopo la sua lettura il controllo è cambiato ancora:
lettura dei file senza traduzione degli a capo, elenco più largo delle righe di fallimento, controllo completo delle ricevute
(stato, job, sorgente, copia, file e byte, sha256 dei sei elenchi) e prova riscritta con i formati veri dello script. Nel
JSON di questo giro il testo di sintesi di `firma` e di `attesa` riporta conteggi diversi da quelli delle loro liste di
controlli (`leggimi` 43 del secondo giro): valgono la tabella qui sopra e `_conteggi`, calcolati dalle liste.

## Secondo giro del 12/12 (sulla bozza corretta) e che cosa è cambiato dopo

Quattro lettori (`fact-checker`, nessun comando) sulla bozza corretta della voce, su questa nota e sugli strumenti rivisti:
149 controlli, 110 confermati, 35 dubbi, 4 errori. I rapporti interi sono in `rilettura_20261212.json`. Non c'è stato un
terzo giro: le correzioni qui sotto le ho ricontrollate io sui file (firma, script, piano, letture) e con le due prove.

| Lettore | Controlli | OK | Dubbi | Errori |
|---|---|---|---|---|
| `voce` (bozza contro letture, firma, script e piano) | 48 | 39 | 7 | 2 |
| `leggimi` (questa nota contro i file e i rapporti) | 45 | 37 | 7 | 1 |
| `attesa` (strumento dell'attesa e la sua prova) | 32 | 17 | 14 | 1 |
| `comparatore` (controllo dell'esito e la sua prova) | 24 | 17 | 7 | 0 |

**I quattro errori, tutti corretti.**

1. `voce` C17 (e `leggimi` 40): la bozza diceva «1 job degli 8 del punto 5». Il tetto di 8 job è al punto 3 della firma
   (`docs/decisioni.md`, riga 8252); il punto 5 (riga 8258) fissa 16 core-ore e 0 GPU-ore. Corretto nella voce e qui sopra.
2. `voce` C47 (e `leggimi` 39): questa nota diceva che il job 66191620 era di «5 minuti». Nella lettura la durata è
   00:00:05, cioè 5 secondi; 5 minuti è il limite chiesto, scritto nella voce del 04/12 dell'altro ramo. Corretto qui sopra
   (`alternativa` E5).
3. `leggimi` 15: questa nota diceva che le due prove «girano anche da questa cartella». Vale solo per
   `prova_aspetta_esito.py`; l'altra va lanciata dalla radice del worktree, e ora lo dice da sola se non trova un file.
4. `attesa` C17: con un «|» nel nome del job lo strumento avrebbe letto lo stato nel campo sbagliato (non per 66835079: il
   suo nome non ne ha). Ora lo stato è il secondo campo chiesto a `sacct`, subito dopo l'id, e il nome è l'ultimo; due casi
   di prova nuovi.

**I dubbi.**

- `voce` C26 e `leggimi` 5: partizione e QoS del job 66191620 non sono nella lettura; stanno nella voce del 04/12 dell'altro
  ramo, riletta con `git grep` sul commit `9cd11feb`. Scritto così nella voce e nella tabella dei file.
- `voce` C30: «dopo una copia non riuscita farebbe lui un tentativo» valeva solo se la copia fallita non ha lasciato nulla.
  Con una copia provvisoria rimasta senza ricevuta lo script rifiuta tutto con codice 1 (righe 323-325 e 497). Precisato.
- `voce` C32: «Budget Free» è una frase del piano (`../LEGGIMI.md`), che la riporta dalla pagina CINECA: scritto così.
- `voce` C36: nel piano il lunedì 14/12 riguardava solo la domanda sul data mover a login chiuso. Nella voce ora è una
  proposta mia: aspettare i nodi seriali fino a lunedì e decidere allora.
- `voce` C38: la riga nel registro prima dello scambio del gruppo 1 non è nella firma (il punto 7 la chiede per il gruppo
  2): nella voce ora è scritta come impegno mio.
- `voce` C41: che un job per i checkpoint di `runs/` aspetterebbe gli stessi nodi è un'ipotesi mia (quel job non è
  preparato): scritto così.
- `voce` C45: «ogni job seriale resta in coda» era una deduzione. Titolo e testo della seconda voce ora dicono ciò che la
  lettura prova (alle 07:07 nessun job della partizione in esecuzione, 0 nodi disponibili) e segnano la deduzione.
- `leggimi` 41: lo sha256 di `outcome_october_20261106.log`, ricalcolato con `shasum -a 256`, è quello scritto sopra; gli
  elenchi `.source.sha256` delle quattro cartelle di `passo6` ci sono (la prova del controllo li usa).
- `leggimi` 42: ricontati gli 86 script (`grep -l lrd_all_serial scripts/slurm/*.sbatch | wc -l`); il comando inviato è in
  `../riapertura_20261211/comando_invio_a1_20261211.txt`; la posizione di `audit.json` viene da `submission_plan.json` (riga
  84, «audit_output») e il suo sha256 da `audit_accounting.json`: due file dello stesso commit `08f92811`. Punti 7, 8 e 9
  della firma riletti (`docs/decisioni.md`, righe 8263-8281).
- `leggimi` 43: vedi la fine della sezione sul primo giro; annotato anche in testa al JSON.
- `leggimi` 45: `critico` e1 era un dubbio, non un errore: corretta la frase al punto 2 dei cinque errori.
- `attesa` C04: i certificati con una riga «Valid» senza inizio o senza fine restano rifiutati (lo strumento aspetta: quello
  di CINECA ha inizio e fine); ora hanno due casi di prova.
- `attesa` C06: le ore sono locali e senza fuso; nella notte di un cambio dell'ora il margine può sbagliare di un'ora.
  Scritto fra i limiti dello strumento; non riguarda dicembre.
- `attesa` C08: lo strumento guarda solo che nell'agente ci sia un certificato a tempo valido adesso, non da chi è firmato
  né se ssh userà proprio quello. Scritto fra i limiti; la riga «Valid» ora deve essere una sola, su una riga intera.
- `attesa` C11: il conto degli errori ssh ora riparte dopo un giro senza certificato, cioè dopo un rinnovo (caso di prova
  `scade_e_torna`). Il conto delle letture senza il job resta com'era, ed è scritto com'è.
- `attesa` C14: `REQUEUED` e `SUSPENDED` (non finali) hanno ora un caso di prova ciascuno.
- `attesa` C16: gli stati finali sono quelli della pagina di manuale di `sacct`; uno stato che lo strumento non conosce viene
  scritto nel file («stato non previsto») e trattato come non finale; un «+» in coda allo stato viene tolto. `NODE_FAIL` e
  `PREEMPTED` restano finali: uscire prima vuol dire solo leggere l'esito prima (il job è inviato senza riaccodamento).
- `attesa` C19 e C20: una scadenza con il fuso e un intervallo non numerico ora sono «uso non valido» (codice 2); il job id
  deve essere di cifre ASCII; un errore non previsto esce con 1, ed è scritto.
- `attesa` C22 e C24: restano limiti dichiarati (l'ultima riga di un errore ssh può nominare l'host; il margine di 90
  secondi non è una garanzia stretta).
- `attesa` C26, C27, C30 e C31: prova riscritta, da 26 a 39 casi. Corretto il commento sul caso `in_scadenza`; la ripresa
  dopo il rinnovo aspetta il messaggio invece di un tempo fisso; il controllo «niente materiale del certificato» guarda
  anche gli errori e cerca impronta, identità, principal, seriale e i blocchi base64; casi nuovi: certificato che scade
  mentre l'attesa gira, errori interrotti da una lettura riuscita, comando ssh che non esiste, nome con «|», stato non
  previsto. Restano non provati senza Leonardo: `ssh-add -L` e il wrapper veri, e una risposta che non arriva entro 120
  secondi.
- `comparatore` D1: il controllo resta più severo della firma per le cinque voci senza byte fissati (pretende i byte del
  `dry-run` dell'11/12); ora lo dice in testa al file e accanto a ogni riga interessata. Un fallimento lì va guardato.
- `comparatore` D2: aggiunto il controllo che il log sia quello del job (nome del file e riga «job: <id> su …»).
- `comparatore` D3: `audit.json` nella radice della cartella: vedi `leggimi` 42.
- `comparatore` D4: prova estesa da 20 a 41 casi (autotest fallito o assente, stato `RUNNING` e `TIMEOUT`, partizione,
  durata, ricevuta di un altro job o senza il confronto storico, dimensioni o albero diversi, blocco in più o mancante, due
  copie provvisorie, quota illeggibile, byte del blocco, «voci rifiutate», log di un altro job, l'esito vero del 12/12 con
  il job in coda, script locale modificato, argomenti mancanti, file assente).
- `comparatore` D5: le righe «voce … DA COPIARE» della prova ora hanno il formato del `dry-run` vero; il rumore
  dell'autotest è abbreviato, e la prova lo dice.
- `comparatore` D6: il controllo ora confronta lo sha256 dello script locale con quello firmato e si ferma se è diverso.
- `comparatore` D7: argomenti mancanti o file assenti danno un messaggio e codice 2, non un'eccezione.
