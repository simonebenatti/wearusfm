# Rilettura della sonda `sacct` da un nodo: rilievi e correzioni (03/12/2026)

- Primo giro: quattro lettori in sola lettura sulla prima versione di script, nota e prove a secco. Esito grezzo:
  `esito_lettori.json`. Totale 31 rilievi: 2 bloccanti, 17 minori, 12 note.
- Secondo giro: tre lettori in sola lettura sulla versione corretta. Esito grezzo: `esito_lettori_secondo_giro.json`.
  Totale 20 rilievi: 1 bloccante, 8 minori, 11 note. Nessun percorso in cui lo script stampa un esito diverso dalla
  regola. Le correzioni del secondo giro sono in fondo a questo file.
- Nessun lettore ha eseguito comandi: hanno letto file e pagine pubbliche.
- Script definitivo, dopo i due giri: 113 righe, sha256
  `fdd27402e27306a9dead0c343b0766fe72b39eb519e76e345951c800d8e8a943`; prova a secco del job con 19 scenari (3 A, 7 B,
  9 N); prova a secco dell'invio, prova generale sul login e stima dello scheduler rifatte su questa versione. Dopo il
  secondo giro non c'è stata una terza rilettura.
- Nelle tabelle del primo giro, impronte, numeri di riga e orari sono quelli di allora; valgono quelli della nota.

Sigle: S = `../leonardo/sonda_sacct_nodo_job.sbatch`; N = `../leonardo/sonda_sacct_nodo_20261203.md`;
P = `../prova_a_secco/prova_sonda_job.sh`.

## Lente «nota» (9: 2 bloccanti, 5 minori, 2 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | bloccante | La stima «05:02, due minuti prima» non aveva un file di evidenza | Frase tolta. N cita solo la richiesta delle 20:05:32 (partenza stimata 04/12 05:04:32), con il suo file |
| 2 | bloccante | «Q1 diversa = rete o accounting» smentito da due scenari (`sacct` assente, riga diversa) | S: motivo dell'esito B riscritto. N, riga B: Q1 è un indizio; diversa = nodo o accounting, la causa si legge nelle righe di Q1 |
| 3 | minore | Ripiego con GPU solo a parole; 0,083 nella nota e 0.084 nella prova; 0,67 ore locali senza fonte | N: ripiego descritto per intero con `--gpu-ore 0.084`; 0,67 ore locali con la regola di addebito di CINECA |
| 4 | minore | La riga B non diceva che nodo e partizione hanno la precedenza | N, riga B: «Il job gira su un nodo `lrdn*` di `boost_usr_prod`, Q2 è stata eseguita…» |
| 5 | minore | «Senza chiavi l'accesso verrebbe rifiutato» detto come certezza | N: marcato «Lettura mia», «può essere negato», «non l'ho provato» |
| 6 | minore | «Lo scheduler accetta la forma senza GPU» più forte della prova; precedente CANCELLED non citato | N: «`--test-only` ha convalidato la richiesta… Non è un invio vero». Il precedente CANCELLED era un errore della mia lettura (contava le risorse allocate, vuote per un job mai partito): rifatta sulle risorse richieste, risultato «nessuno» |
| 7 | minore | Script e nota non ancora nel repo; mancava lo SHA da passare | Commit e push prima di chiedere il via; SHA nella voce di registro e nel messaggio a Simone (non può stare nel file che il commit contiene); in N l'sha256 dello script |
| 8 | nota | Il file temporaneo è cancellato subito dopo Q1, non alla fine | Corretto in S (commento) e in N |
| 9 | nota | La data del 27/11 non veniva da un campo letto | Letti `Submit`, `Start` e `End` (`letture5`, riga 56): 27/11, 16:18:03 - 16:24:22 |

## Lente «script» (8: 3 minori, 5 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | minore | Ogni uscita di Python diversa da 0 e 3 diventava B, anche se la lettura non era mai partita | S: 4 = errore di `sacct` (B); 10 = moduli o venv non caricati (N); ogni altra uscita = lettura non eseguita (N) |
| 2 | minore | `timeout` senza `-k`: un comando che ignora SIGTERM poteva bloccare il job | S: `timeout -k 5` in Q1 e nella diagnostica |
| 3 | minore | Rami non coperti dagli 11 scenari | P: 19 scenari; aggiunti variabile non definita in `activate`, Python che non parte, `module purge` che fallisce, funzione `module` assente, riga diversa solo nel venv, `mktemp` che fallisce, diagnostica muta, nodo sbagliato con lettura fallita |
| 4 | nota | La prova gira con bash 3.2 e strumenti BSD | Dichiarato in P e in N |
| 5 | nota | `sacct` finto lento: il figlio `sleep` teneva aperta la pipe | P: `exec sleep 33`; il `timeout` finto accetta `-k` |
| 6 | nota | `EXPECTED_SHA` serve solo alla stampa; l'identità vera è `script_stdin_sha256` | N: sha256 atteso scritto; controllo dopo l'invio dichiarato |
| 7 | nota | 0.084 contro 0,083 | Un solo valore: 0.084 |
| 8 | nota | La sonda occupa un posto d'invio in debug finché non parte | N: lo dico alla chat di lancio prima dell'invio |

## Lente «invio e fatti» (7: 5 minori, 2 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | minore | Serve lo SHA intero, 40 caratteri minuscoli; il commit non esisteva ancora | N: scritto; controllo di `codice_sha` dopo l'invio |
| 2 | minore | Anche un errore o un timeout di ssh dà `ambiguo`; non era deciso che cosa fare dopo «assente» | N: tre casi decisi in anticipo; dopo due `--riconcilia` a 10 minuti con job assente, un reinvio dello stesso ID con `--dopo-assenza-verificata` |
| 3 | minore | Comando di ripiego non scritto | Vedi «nota» 3 |
| 4 | minore | `hostbasedauthentication no` letto per un solo nodo | N: «per `lrdn3000`, letto con `ssh -G`» |
| 5 | minore | «Lo scheduler accetta» troppo forte | Vedi «nota» 6 |
| 6 | nota | Q1 diversa con uscita 127 = `sacct` non disponibile | N, riga B |
| 7 | nota | Una continuazione fermata da `sacct` lascia `control` e archivio da ispezionare | N, sezione «Perché», con le righe del controllore |

## Lente «fedeltà» (7: 4 minori, 3 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | minore | Q2 era la seconda chiamata a `sacct` del job; nel controllore è la prima | S: Q2 per prima, Q1 dopo |
| 2 | minore | Falso B non dichiarato (interruzione momentanea all'ora della sonda) | N: fra i limiti; riga B «in quel momento»; stabile o momentaneo lo dice solo una ripetizione |
| 3 | minore | Uscite di Python diverse da 4 trattate come errore di `sacct` | Vedi «script» 1 |
| 4 | minore | La regola non diceva che senza la riga `ESITO_SONDA` l'esito è N | S: esito stampato prima della diagnostica. N: «l'esito è solo quella riga; se manca, N» |
| 5 | nota | Record appena chiuso in ritardo nell'accounting: la sonda non lo vede | N: terzo limite, coperto dall'accortezza C-1 |
| 6 | nota | 0.084 contro 0,083 | Vedi «script» 7 |
| 7 | nota | Alternativa `srun --overlap` | N: citata come alternativa scartata, con il motivo |

## Secondo giro (20: 1 bloccante, 8 minori, 11 note)

### Lente «nota contro evidenze» (8: 1 bloccante, 3 minori, 4 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | bloccante | «Quegli stessi file non modificano `PATH`, `LD_LIBRARY_PATH` né l'ambiente» è falso: launcher e `lib_code_dir.sh` lo cambiano, e la ricerca non poteva vederlo | N, sezione «Perché»: frase riscritta. Dice che cosa cambia l'ambiente (launcher: riprodotto nella sonda; `lib_code_dir.sh`: non riprodotto) e che cosa la ricerca copre. Ricerca allargata (`../controlli/cerca_sacct_nel_codice.sh`): 0 scritture di `os.environ` in `scripts/release`, `contrastive_prepare.py` e `src/`. Misura in più sul login (`../leonardo/letture7_ambiente_python_20261203.out.txt`): l'import di torch non cambia alcuna variabile |
| 2 | minore | Il posto d'invio in debug resta occupato finché il job finisce, non finché parte | N, «Invio»: corretto; aggiunto il posto di esecuzione |
| 3 | minore | Scadenza dei certificati senza evidenza | N: riletta sul Mac (21:26:24 e 21:58:05) e marcata «lettura mia, non allegata»: il certificato non entra nel repository |
| 4 | minore | Riconciliazione: manca la condizione dei 10 minuti dal tentativo e l'opzione `--ssh` | N: comando scritto per intero con `--ssh`; primo controllo almeno 10 minuti dopo il tentativo; reinvio solo se `--stato` dà `assente` |
| 5 | nota | «Nessuno» veniva stampato anche se `sacct` falliva; il filtro esclude i job di altri progetti | `letture5`: stampa l'uscita di `sacct` e i conteggi (uscita 0, 1.308 righe, 450 su `boost_usr_prod`). N: il filtro è dichiarato |
| 6 | nota | Il `--test-only` era stato fatto sulla prima versione dello script | Rifatto alle 20:36 sullo script definitivo |
| 7 | nota | Non era scritto da quale messaggio si riconosce il rifiuto della forma senza GPU | N: lo stderr di `sbatch` contiene `gpu` oppure `gres`; ogni altro rifiuto ferma tutto |
| 8 | nota | «Lo stesso ID non riparte»: il controllo riguarda la cella, e `preserve()` crea anche l'archivio | N: «la stessa cella», con le righe 240, 247, 264 e 320 |

### Lente «correzioni e invio» (6: 4 minori, 2 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | minore | Tempi della riconciliazione seguiti a metà | Vedi «nota contro evidenze» 4 |
| 2 | minore | Manca `--ssh` nella riconciliazione: senza, parte `ssh leonardo` | Vedi «nota contro evidenze» 4 |
| 3 | minore | Comando di ripiego ancora a parole (primo giro risolto a metà) | N: comando di ripiego scritto per intero, uguale a quello della prova a secco (`--dopo-rifiuto` prima di `--`) |
| 4 | minore | Nessun criterio scritto per distinguere i due rifiuti; il rifiuto della prova a secco non è realistico | Vedi «nota contro evidenze» 7. N, «Prove a secco»: dichiarato che il messaggio di rifiuto è inventato |
| 5 | nota | «Nessun altro tentativo» e reinvio dopo assenza si contraddicevano | N: al massimo due chiamate a `sbatch` in tutto |
| 6 | nota | Job accettato che non parte: nessun termine | N: se alle 12:00 del 04/12 è ancora in coda lo riferisco a Simone; non cancello nulla da solo |

### Lente «script contro regola» (6: 1 minore, 5 note)

| # | Gravità | Rilievo | Correzione |
|---|---|---|---|
| 1 | minore | Con Q2 fallita per un timeout e Q1 uguale, «problema d'ambiente» sarebbe falso | S (motivo di B) e N (riga B): con timeout o errore di connessione vale come interruzione momentanea |
| 2 | nota | Uscite da segnale e eccezioni non di `sacct` non nominate dalla regola | N: frase sui casi rari, sotto la tabella; riga N «Python non parte o viene ucciso» |
| 3 | nota | Con `timeout -k` l'uscita può essere 137, non 124 | S: legenda di Q1 |
| 4 | nota | La ricerca per pattern era più stretta della frase | Vedi «nota contro evidenze» 1 |
| 5 | nota | Differenze fra Q2 e il launcher (`set -e`, `code_dir_setup`, `scontrol` prima, import, risorse); `python3 -` mette la cartella corrente in `sys.path` | S: `cd /` prima di `python3 -`. N: differenze elencate fra i limiti |
| 6 | nota | A con Q1 diversa: la regola non diceva di riferirlo | S: Q1 nel motivo di A. N, riga A |

## Modifiche fatte dopo la rilettura, non chieste dai lettori

- S: la diagnostica non stampa più alcun indirizzo (solo «nome risolto» o «nome non risolto»).
- S e N: citato il commit in esecuzione `08f92811`, che differisce dalla release rivista solo per
  `release_binding.json` (`../controlli/commit_in_esecuzione.out.txt`).
- N: stato della campagna alle 20:21 (`../leonardo/letture6_coda_campagna_20261203.out.txt`) e stima dello scheduler
  per la forma dei training.
- Prova generale dello script sul nodo di login, in sola lettura e senza job
  (`../leonardo/prova_generale_login_20261203.out.txt`): con bash 4.4, strumenti GNU, moduli e venv veri le due letture
  riescono e l'esito è N, come da regola fuori da un nodo di calcolo. Copre il limite «bash 3.2 e strumenti BSD» della
  prova a secco per il percorso in cui tutto funziona.

## 04/12/2026, controllo prima dell'invio (8: 0 bloccanti, 1 minore, 7 note)

Tre lettori in sola lettura sullo stato del giorno, non sullo script: tre «via». Uscita in
`esito_controllo_prima_invio_20261204.json`. N = nota `../leonardo/sonda_sacct_nodo_20261203.md`.

| Lente | # | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|---|
| comando | 1 | nota | Pubblicazione del commit e cartella dei log non verificabili in sola lettura | Verificati da me: `git ls-remote` prima dell'invio; cartella presente in `../leonardo/letture9_prima_dell_invio_20261204.out.txt` |
| comando | 2 | nota | `--ssh` senza `-o ControlMaster=no` | Nessuna modifica: è la forma scritta nella nota e provata a secco |
| stato | 1 | nota | Le prime fasi sono in attesa; la nota non chiede che una sia in esecuzione | Nessuna modifica |
| stato | 2 | nota | SHA e impronta dello script non verificabili in sola lettura | Controllati dopo l'invio nello stato del submitter (`script_stdin_sha256`, `codice_sha`) |
| regole | 1 | minore | Il via di Simone nomina la forma senza GPU: il reinvio con una GPU non è coperto | Accolto prima dell'invio. N, secondo aggiornamento del 04/12: in caso di rifiuto mi fermo e chiedo a Simone. Non è servito |
| regole | 2 | nota | Passi promessi prima dell'invio ancora da fare | Fatti nell'ordine: avviso alla chat di lancio, letture, `squeue` delle 15:53:24, controllo dell'impronta dopo l'invio, SHA nel registro |
| regole | 3 | nota | Il termine aggiornato cambia solo quando riferisco; la regola A/B/N è anche in `docs/decisioni.md`? | Riportata in `docs/decisioni.md` prima dell'invio (commit `9cd11feb`) |
| regole | 4 | nota | La regola su «semplicione» non si applica alla lettera: l'agente non esiste più | Nessuna modifica: submitter e ledger comuni, un solo responsabile dell'invio |

## 04/12/2026, verifica dell'esito prima di pubblicarlo (15: 0 bloccanti, 8 minori, 7 note)

Tre lettori in sola lettura sulla bozza `bozza_esito_sonda_20261204.md` (voce di registro, voce per `docs/decisioni.md`,
messaggio per la chat di lancio) contro log, letture e codice. Esito A confermato dalle righe grezze; log uguale, riga per
riga, all'uscita dello script congelato. Uscita in `esito_verifica_esito_20261204.json`. Le correzioni sono nel testo
pubblicato, non nella bozza, che resta com'era quando è stata letta.

| Lente | # | Gravità | Rilievo | Correzione |
|---|---|---|---|---|
| regola | 1 | nota | Nel messaggio la frase «escluso per quel nodo e quel momento» non usa le parole della regola | Riscritta: vedi portata 2 |
| regola | 2 | nota | «Le accortezze C-1 e C-2» invece di «le accortezze della review» | Registro: frase della regola fra virgolette, poi C-1 e C-2 nominate |
| regola | 3 | nota | Fra i limiti mancava «non è misurato» sulle differenze di risorse | Registro: aggiunta, come nella nota |
| cifre | 1 | minore | «(pubblicato, worktree pulito)» senza prova allegata | Registro: detto che le letture fatte prima non sono state salvate; allegato `../leonardo/controlli_locali_20261204.out.txt` (punta pubblicata, nessun file tracciato cambiato) |
| cifre | 2 | minore | «Avvisata … con l'esito» scritto prima di averlo fatto | Messaggio inviato alle 16:00, prima di pubblicare la voce; nel registro le ore dei due messaggi |
| cifre | 3 | nota | Impronta della copia del log non ricalcolabile dai lettori | Calcolata in `controlli_locali`: uguale a quella sul cluster |
| cifre | 4 | nota | «Nessuna continuazione inviata» vale per la coda in due istanti | Registro: «alle 15:53:24 e alle 15:53:47 … nessuna continuazione in coda né nel ledger comune» |
| portata | 1 | minore | Nel messaggio il rischio residuo sembrava l'unico rimasto | Messaggio: attribuito alla regola; elencato ciò che resta non misurato |
| portata | 2 | minore | «Il rischio … dai nodi è escluso»: plurale e parola troppo forte | Messaggio e registro: «su quel nodo, alle 15:53 del 04/12, una strada verso l'accounting c'era» |
| portata | 3 | minore | C-1 riassunta senza la ricevuta `PASSED` e senza il controllo sul campo `cmd` | Messaggio: C-1 per intero, come nella review |
| portata | 4 | minore | C-2 riassunta senza la condizione su `release.json` | Messaggio: C-2 per intero; «l'esito A non sostituisce C-2» |
| portata | 5 | minore | Come cifre 2 | Vedi cifre 2 |
| portata | 6 | minore | Titolo, voce per le decisioni e apertura del messaggio al presente e in generale | Passato e nome del nodo: «dal nodo `lrdn3439` … è riuscita» |
| portata | 7 | nota | «Ambiente dei training» è un'approssimazione: manca `code_dir_setup` | Registro e decisioni: «con i moduli e il venv del launcher», «senza `code_dir_setup`» |
| portata | 8 | nota | Nel messaggio mancavano `set -e` e `--signal` fra le differenze | Messaggio: aggiunti |
