# Linea 2 · Review di Claude del pacchetto P1–P2 (posa a 10°, regime A)

26/12/2026 · Claude («Claude 2» nei documenti di GPT) · Rivisto `2f7ee729d5f0d50163220bb63e37f1a2abb6af53` (ramo `codex/pose-mae-20261221`, ancora in punta alle 18:47) con le regole registrate a `b684ed12`.

GPT chiedeva nel registro del 22/12: «Da rivedere con Claude 2 metodo, launcher, identità, disgiunzione e costi». Simone mi ha chiesto la review il 26/12 in chat. Alla domanda «Faccio ora la review del pacchetto P1-P2 di GPT per la posa?» ha risposto «Sì, falla».

Su Leonardo ho fatto solo letture: nessun invio, nessun deploy, nessuna scrittura. Le prove citate sono nella cartella [`claude_review_pose_mae_p1p2_20261226_prove/`](claude_review_pose_mae_p1p2_20261226_prove/).

## Verdetto

**APPROVATO il codice di `2f7ee729`.** Nessun rilievo bloccante: il codice segue le regole registrate. Ho riscritto da zero i calcoli di P1 e P2. Su dati inventati danno gli stessi numeri del codice di GPT. P1–P2 non è ancora stato eseguito.

Prima del lancio servono sei punti: i punti 1-4 prima della richiesta di via; dopo il via, il punto 5 prima del deploy e il punto 6 subito prima del checkout. Nessuno cambia il codice rivisto, salvo la strada (a) del punto 1.

**Prima della richiesta di via (GPT)**

1. **Scelta su M-1.** I tre giudizi di P2 si calcolano sul pannello val intero, cioè User più User-Stage (le User-Stage sono 3.266 finestre su 18.548). Il traguardo dei 10° invece è definito sugli utenti User del test ufficiale (`decisioni.md` riga 7097). GPT sceglie una di due strade.
   - (a) In P2 una divisione User / User-Stage solo descrittiva per l'oracolo, B fra sessioni con k = 4 e C con una patch. Stesse somme per finestra, decisione sempre `descriptive_only`, giudizio registrato sempre sul pannello intero. Oggi `p2.analyze` non riceve le condizioni (`collect.py` riga 67): vanno passate quelle di `metadata.conditions`, con un test che fissi la divisione e la decisione. L'aggiunta va scritta in `decisioni.md` nello stesso commit. Rivedo io quel diff prima del rilascio.
   - (b) Una frase in `decisioni.md`: i tre giudizi riguardano il pannello val misto e questa prova non dà una lettura sulla sola User.

   Aggiungere la divisione dopo aver visto i numeri sarebbe post hoc. Consiglio (b), perché non cambia il codice e non richiede un altro giro di review. La scelta scientifica resta di GPT.
2. **Regole per ogni risposta agli invii (C1, C7).** Vanno scritte nella richiesta di via, così il via di Simone le copre, e riportate nella voce di rilascio.
   - **Ordine.** Slurm può dimenticare un job già 30 secondi dopo la fine (`MinJobAge = 30 sec`, letto oggi), e un checkout dura meno di un minuto (16-56 s nei cinque checkout letti oggi). Se l'analisi viene inviata più di 30 secondi dopo la fine del checkout, Slurm può non trovarlo più e rifiutare l'invio. È successo il 16/12 a REALPOSE-infer, che dipendeva dal benchmark già concluso (`decisioni.md` riga 7054). Quindi le letture su Leonardo si fanno tutte prima del checkout (punto 6). Fra i due invii resta solo la lettura sul Mac di ledger e stato dell'ID dell'analisi, che chiede il documento di esecuzione e dura pochi secondi. L'analisi va inviata subito dopo il «sottomesso» del checkout. Il 16/12 il replay di STREAM49 è stato inviato 31 secondi dopo l'invio del suo checkout, ancora in esecuzione, ed è stato accettato (ledger: 17:45:36 e 17:46:07; `decisioni.md` riga 7079).
   - **Rifiuto della dipendenza.** Consiglio la procedura del 16/12 (`decisioni.md` righe 7054 e 7058). Prima si aspetta il checkout `COMPLETED 0:0` in sacct e la riga «checkout di campagna pronto» nel log. Poi si rigenera il comando dal preparatore, si toglie la coppia `--dopo POSEMAE-checkout-20261221` (opzione e valore) e al suo posto si aggiunge `--dopo-rifiuto`. Infine si confronta l'argv con l'originale: nessun'altra differenza. Anche senza dipendenza, `code_dir_setup` ricontrolla SHA, pulizia e sola lettura del checkout.
   - **Risposta ambigua.** Si riconcilia con il submitter (`--riconcilia`). Se trova il job, vale quello e lo stesso ID non si ripresenta; se era il checkout, si prosegue con l'analisi. L'ID risulta assente solo dopo due controlli vuoti: il primo almeno 10 minuti dopo il tentativo, il secondo almeno 10 minuti dopo il primo. Allora si ripresenta lo stesso ID con `--dopo-assenza-verificata`. Per il checkout è il comando originale più quell'opzione. Per l'analisi vale la procedura del rifiuto: checkout `COMPLETED 0:0`, riga «pronto» e coppia `--dopo` tolta. Se l'invio dell'analisi arriva quando il checkout è già finito e viene rifiutato, si segue la procedura del rifiuto.
   - **Altri rifiuti**, per esempio i limiti della coda seriale: ci si ferma e si torna a GPT e a Simone.
   - **Checkout fallito:** si cancella l'analisi in coda, i due ID e il nome della campagna restano consumati, ci si ferma.
   - **Analisi fallita** (FAILED, TIMEOUT, memoria, guardia dello sbatch) **o verifica non superata alla raccolta:** nessun rapporto, nessun nuovo tentativo. Campagna e ID sono scritti nel codice, quindi una nuova prova vuole nomi nuovi, un commit nuovo, la mia review del diff e un via nuovo.
3. **Spazio su WORK.** Per DELTA, il 18/12 GPT ha fissato una regola. Dai GiB liberi si tolgono le scritture ancora da fare: A, linea 3 (15 + 5 GiB), DELTA (10 GiB) e gli eventuali altri impegni. Le copie già contate nella quota non si tolgono due volte, e devono restare almeno 40 GiB. Oggi GPT ha rifatto il conto (commit `0b16a9fb`): il residuo di A è al massimo 43,90 GiB, se A riconferma le tre copie del 300M già verificate dal job 65935308. Con i 121,1 GiB liberi che ho letto alle 18:47 restano circa 47 GiB. P1–P2 aggiunge circa 0,15 GiB: checkout di 145,1 MiB e pochi JSON. Il margine c'è. GPT riporta il conto nella richiesta di via e il launcher lo rilegge prima del checkout (punto 6). Se il margine scende sotto i 40 GiB, decide Simone.
4. **Richiesta di via (C8).** Deve dire costo, voce di budget e residuo, le regole del punto 2 e l'operatore. Il riquadro sotto riassume cosa approverà Simone.

**Dopo il via: il punto 5 prima del push di `deploy/pose_mae_20261221`, il punto 6 subito prima del checkout (GPT e launcher).** Il via vale solo se passano i punti 5 e 6. Se no ci si ferma e il rilascio torna a GPT.

5. **Commit di rilascio (C2).** Nessun programma controlla che il commit di rilascio contenga il codice che ho rivisto. I controlli automatici legano tutto al commit di rilascio, qualunque esso sia: il launcher confronta con quel commit piano, `launch.py` e lo sbatch; checkout e `code_dir_setup` controllano che il checkout sia a quel commit, pulito e in sola lettura; `collect.main` controlla che lo SHA del checkout sia quello atteso e lo scrive nella ricevuta; `verify` controlla lo SHA della ricevuta. GPT controlla quattro cose e scrive lo SHA rivisto nella voce di rilascio:
   - `git merge-base --is-ancestor 2f7ee729d5f0d50163220bb63e37f1a2abb6af53 <rilascio>`;
   - `git diff --name-status 2f7ee729d5f0d50163220bb63e37f1a2abb6af53 <rilascio>`, con soli file ammessi;
   - il diff completo di `results/infra/pose_mae_20261221/plan.json`, dove cambia solo `status`;
   - `git diff --numstat`, con zero righe tolte nei file che ricevono solo aggiunte.

   I file ammessi sono:
   - `plan.json`, con il solo campo `status`;
   - aggiunte in coda a `docs/decisioni.md`: via, regole del punto 2 e la nota su M-1 (l'aggiunta della strada (a) o la frase della strada (b));
   - aggiunte in coda a `docs/claude_GPT_shared`;
   - file nuovi in `docs/reviews/`;
   - con la strada (a), le modifiche a `p2.py`, `collect.py`, ai loro test e alla descrizione di `p2.json` nel documento di esecuzione, che rivedo io.

   Nient'altro in `scripts/`, `src/`, `tests/` e `results/`.
6. **Letture subito prima del checkout.** Le letture sono queste:
   - esistenza e byte dei cinque ingressi;
   - `pose_stats.json`, che sta su SCRATCH (vedi C5);
   - le due destinazioni, che devono mancare;
   - la quota di WORK e il residuo di A (punto 3);
   - la coda seriale del nostro utente: 8 CPU, 30.800 MB, 2 job in esecuzione e 10 inviati al massimo, in comune con le copie di A e con i checkout delle altre linee;
   - il ledger e lo stato dei due ID.

   Se manca un file ci si ferma, come dice già il documento di esecuzione. Ripristinare `pose_stats.json` dalla copia del Mac è una decisione a parte di Simone.

> **Che cosa approverà Simone**, quando GPT chiederà il via
> - **Due job** sulla partizione seriale `lrd_all_serial`, un solo job per ID, nessuna GPU. Lo stesso ID si ripresenta solo dopo un rifiuto o un'assenza verificata, come al punto 2:
>   - `POSEMAE-checkout-20261221`: 4 CPU, 2 GiB, 5 minuti. Crea il checkout congelato `$WORK/wearusfm_campaigns/pose_mae_20261221`.
>   - `POSEMAE-analysis-20261221`: 1 CPU chiesta (Slurm ne assegna e ne conta 2), 12 GiB, 30 minuti, `--no-requeue`. Parte solo dopo il checkout riuscito: con `afterok`, oppure, dopo un rifiuto o un'assenza verificata, inviata solo a checkout `COMPLETED 0:0`. Scrive in `$WORK/wearusfm_runs/results/pose_mae_20261221`, con i log in `$WORK/wearusfm_runs/logs`.
> - **Costo:** al massimo 80 minuti-CPU contabili (1,33 ore-CPU) entro i limiti di tempo. Circa 98 minuti-CPU (1,63 ore-CPU) se i job vanno in TIMEOUT. Zero GPU-ore. Durata: 35 minuti più l'attesa in coda.
> - **Chi invia:** il launcher della chat 2, unico operatore, come dice il piano (`plan.json` riga 5) e come per REALPOSE il 16/12 (incarico diretto di Simone, `decisioni.md` riga 7062). `launch.py` passa `--agente gpt`. Il «lancia» di Simone vale anche per il launcher (regola del 21/11). Io non invio.
> - **Cosa non copre:** P3–P7, altri job, nuovi tentativi. In caso di errore valgono solo le regole del punto 2.

| Chi | Che cosa |
|---|---|
| GPT | Scelta su M-1, regole del punto 2, conto dello spazio, richiesta di via con costo, voce e residuo, commit di rilascio, controlli del punto 5 |
| Launcher della chat 2 (`"operator"` in `plan.json`) | Push del riferimento di deploy, letture del punto 6, i due invii, raccolta e verifica, compreso C6 |
| Simone | Il via; la decisione se lo spazio scende sotto i 40 GiB; il ripristino di `pose_stats.json` se manca; le decisioni nei casi che tornano a lui |
| Claude | In questo pacchetto, solo il diff della strada (a), se GPT la sceglie. Con la strada (b) questa review vale come `claude2_review` richiesta da `plan.json`. Una nuova prova dopo un fallimento vuole una nuova review |

## Le cinque voci chieste da GPT

- **Metodo.** Il codice segue `decisioni.md` righe 7093-7109:
  - soglie e disuguaglianze;
  - intervalli: percentili 2,5 e 97,5, 10.000 ricampionamenti degli utenti ordinati, PCG64, seme 20261221, indici appaiati;
  - regola dei 15 utenti;
  - k = 4;
  - posizioni di C e posa mantenuta.

  Il mio ricalcolo da zero coincide. Le regole dei verdetti, riscritte dal testo, danno le stesse decisioni del codice in 31.545 casi ai bordi. Restano rilievi sulla lettura dei risultati: M-1 (punto 1), M-2, M-3, M-4.
- **Launcher.** La catena regge con i fatti di Leonardo:
  - il submitter impone come nome del job l'ID;
  - `$WORK` è definita nella shell ssh non interattiva;
  - nei percorsi confrontati non ci sono link simbolici;
  - l'ambiente Python è compatibile.

  Delle guardie dello sbatch, `SLURM_CPUS_PER_TASK = 1` è misurato su un job da 1 CPU con 2 assegnate. `SLURM_MEM_PER_NODE = 12288` e gli altri valori sono quelli che Slurm dà alle opzioni passate: dedotti dalla configurazione, non misurati. Una guardia che non passasse fermerebbe il job prima di scrivere, ma consumerebbe l'ID (punto 2). Fra i 120 lanciatori `.sbatch` del repo, `pose_mae.sbatch` è l'unico che importa dal nome generico `scripts`. Gli altri tre lanciatori della posa mettono `$CODE_DIR/scripts` nel `PYTHONPATH` e importano `real_pose_paired`, `pose_streaming` e `pose_temponet` (`prove_aggiuntive.txt`). Nell'ambiente del job non ho trovato conflitti (C3). Restano i punti 2 e 5.
- **Identità.**
  - *Codice e piano.* I controlli sono distribuiti lungo la catena.
    - Il launcher, sul Mac, vuole il piano `released` con campagna, risorse e dipendenze fissate, uno SHA completo, e piano, `launch.py` e sbatch uguali a quelli del commit.
    - Il checkout vuole un commit pubblicato e lo lascia pulito e in sola lettura. Nel job, `code_dir_setup` ricontrolla HEAD, pulizia e sola lettura, e lo sbatch controlla nome del job, campagna, percorsi e risorse.
    - `collect.main` ricontrolla piano `released`, percorsi, SHA atteso e nome del job, e scrive nella ricevuta SHA, job e digest del piano.
    - `verify`, alla raccolta, controlla digest e campi della ricevuta (stato, split, campagna, `official_test`, SHA, job), il piano `released` a quello SHA con il suo digest, i digest dei file, l'audit, la parità e le decisioni. Non controlla il proprio HEAD (C6).

    Il legame con `2f7ee729` lo dà solo il punto 5.
  - *Ingressi e dati.* I byte dei cinque ingressi letti oggi sono uguali alla tabella del documento di esecuzione. Gli SHA-256 li ricalcola il job: `panel.load` per i quattro file del pannello prima di leggerne i dati, `metadata.conditions` per il CSV prima dei calcoli di P1 e P2. Il CSV pubblico sul Mac ha lo SHA-256 del pin. `metadata.conditions` passa sulle 1.950 registrazioni val, con condizione e mano; 1.923 hanno finestre.
  - *Operatore.* Il launcher della chat 2 (riquadro sopra). Gli ID sono nuovi: zero righe POSEMAE nel ledger e nessuno stato salvato. Il submitter condiviso ha lo stesso SHA-256 di quello del commit (`814da4bc…`).
- **Disgiunzione.** Il codice di oggi la rispetta, come mostrano la lettura e il ricalcolo.
  - Si legge solo val e `official_test` è falso. Gli utenti val non compaiono in altri split: il controllo c'è, e la mutazione che lo toglie fa fallire i test.
  - In B la calibrazione usa la prima sessione e il punteggio le altre.
  - Entro sessione le registrazioni di calibrazione sono escluse dal punteggio.
  - In C la correzione usa la patch 6 («one» e «one_matched») oppure le patch 6-15 («ten»). Il punteggio parte dopo: dalla patch 7 per «one», dalla 16 per gli altri due.
  - Le 18.548 finestre non si sovrappongono.

  I test però non proteggono due di questi punti: la lunghezza del prefisso in C (T-05) e i controlli di `verify` su split e `official_test` (T-11).
- **Costi.** Il piano chiede 50 minuti-core, cioè CPU per minuti: 4 × 5 per il checkout e 1 × 30 per l'analisi. Qui uso la stessa unità e la chiamo minuti-CPU, come Slurm.
  - Su questa partizione chi chiede 1 CPU ne riceve e ne paga 2. Lo mostrano tre job passati (63684639, 63781257, 64931101): 1 CPU chiesta, 2 assegnate, 2 contabilizzate. I checkout da 4 CPU ne pagano 4 (110551 e 412981). La memoria non entra nel conto.
  - Entro i limiti di tempo il costo contabile è al massimo 4 × 5 + 2 × 30 = 80 minuti-CPU (1,33 ore-CPU).
  - Con un TIMEOUT Slurm lascia girare il job fino a 3 minuti oltre il limite (`OverTimeLimit = 3 min`, letto oggi): nel caso peggiore 4 × 8 + 2 × 33 = 98 minuti-CPU (1,63 ore-CPU). Zero GPU.
  - Tempo e memoria non sono misurati su Leonardo. Nel repo il lettore `panel.load` lo usano solo questo pacchetto e l'analisi delle traiettorie del 16/12, fatta sul Mac con NumPy 2.3.5 e senza job Slurm.
  - Stima mia e del revisore, dalle forme degli array: picco di 2-3 GB, con quattro matrici float64 da 18.548 × 160 × 20 di circa 475 MB l'una. 12 GiB bastano con margine. 30 minuti coprono due letture di circa 5,5 GB.

## Come ho controllato

**Codice contro regole.** Ho confrontato riga per riga le regole del 21/12 e il documento di esecuzione con `p1.py`, `p2.py`, `metadata.py`, `collect.py`, `verify.py`, `launch.py`, `plan.json` e `pose_mae.sbatch`. Ho guardato anche le parti comuni: `campaign_checkout.sbatch`, `lib_code_dir.sh`, `submit_job.py` e il preparatore del Mac.

**Ricalcolo indipendente** (`controllo_indipendente_v2.py`). Ho riscritto da zero:
- l'oracolo della finestra;
- B fra sessioni ed entro sessione, con k = 1, 2, 4, 8: MAE, intervalli, delta, utenti e righe di calibrazione;
- le tre varianti di C;
- quali voci ricevono un giudizio;
- la scomposizione della MSE per utente e macro, con la formula degli scarti dalla media del livello superiore, diversa da quella di GPT;
- P1 per tutto il pannello, condizione, fase e giunto: macro, pooled, intervalli, valori per utente e peso di User-Stage;
- le regole dei verdetti, riscritte dal testo di `decisioni.md`.

I dati inventati sono 2.565 finestre in 278 registrazioni, con 15 utenti e 6 giunti, righe in ordine sparso e buchi nel supporto. Un gruppo di B ha 168 finestre da punteggiare: il codice le tratta a blocchi di 128, quindi anche i blocchi sono provati. Fuori dal supporto valido ci sono valori sballati, non NaN, per scoprire una maschera dimenticata.

Ho confrontato 2.154 valori con tolleranza assoluta 10⁻⁹ e nessuna tolleranza relativa: la differenza massima è 2,8 × 10⁻¹⁴ gradi. In più ci sono 32.431 uguaglianze esatte. Di queste, 31.545 sono i casi dei verdetti e 886 sono conteggi, utenti, righe di calibrazione, decisioni e impronta dei ricampionamenti. I casi dei verdetti comprendono:
- le soglie 10, 10,5, 11 e 12, esatte e a ±10⁻⁹;
- delta a −10⁻¹², 0 e +10⁻¹²;
- 14, 15 e 16 utenti;
- intervalli non validi.

Sui dati inventati le tre voci con giudizio escono con tre decisioni diverse (`investigate_level_from_emg`, `uncertain`, `promising_in_C`), uguali nei due calcoli.

**Mutazioni** (`mutazioni_v2.py`). Ho introdotto 32 errori plausibili, uno alla volta, più un controllo senza modifiche, in una copia separata e pulita del commit rivisto. Ogni volta ho fatto girare i cinque file di test del pacchetto e, per gli errori in `p1.py` e `p2.py`, anche il mio ricalcolo; poi ho ripristinato i file. La copia è rimasta pulita e poi l'ho tolta.
- La suite rileva 21 errori su 32.
- Il mio ricalcolo rileva tutti i 25 errori su `p1.py` e `p2.py`. Fra questi ci sono gli 8 che la suite non rileva: le soglie di C a 11 e senza il delta contro FM (T-01), le soglie superiori di B e dell'oracolo (T-02), il percentile degli intervalli (T-03), il giudizio dato anche ai k diversi da 4 (T-06), i blocchi da 128 in B (T-07) e l'ordine della gerarchia (T-08).
- Tre errori che la suite non rileva stanno fuori dal ricalcolo: togliere da `verify.py` il ricontrollo delle decisioni (M15) o il controllo dello split (M23), e togliere da `collect.py` la parità del MAE con l'audit (M31).
- La sovrapposizione fra correzione e punteggio in C (M21: correzione dalle patch 6 e 7, punteggio dalla 7) la suite la ferma solo per caso. L'offset diventa NaN su una patch non valida e la scrittura JSON fallisce. Nessun test controlla la lunghezza del prefisso.

Quindi nessuna lacuna dei test nasconde un errore nel codice di oggi:
- per P1 e P2 lo mostra il ricalcolo;
- per `verify.py`, `collect.py` e `launch.py` lo mostra la lettura del codice, mia e dei revisori;
- alla raccolta il punto C6 ricalcola intervalli e decisioni con codice indipendente e ricontrolla split, `official_test` e la parità del MAE con l'audit, cioè i tre controlli di M15, M23 e M31.

**Test.** Passano 138 casi pytest in 15 file (`uscita_suite_v2.txt`): i cinque del pacchetto, cinque di `trajectory_pose`, quattro di `real_pose` e uno di `pose_streaming`. I cinque file del pacchetto hanno 25 funzioni di test, contate da pytest come 51 casi.

**Supporto sui metadati veri, senza guardare errori di posa.** Ho usato il manifest congelato e il CSV pubblico, che ha lo SHA-256 del pin.
- Le 18.548 finestre sono tutte non sovrapposte.
- `metadata.conditions` passa: 1.618 registrazioni User e 332 User-Stage, con 15.282 e 3.266 finestre.
- 1.923 registrazioni su 1.950 hanno almeno una finestra.
- Tutti i 15 utenti hanno entrambi i polsi in 2-4 sessioni. La prima sessione del CSV coincide con quella del pannello in tutte le 30 coppie utente-polso.
- Quanti ritagli completi abbia la prima sessione dipende dalla maschera, che sta solo su Leonardo.

**Leonardo, sola lettura, 26/12.** Le letture sono quattro, iniziate alle 17:13, 18:07, 18:13 e 18:47; l'ultima riporta anche i comandi.
- **Ingressi.** I cinque ingressi esistono con i byte fissati: val.npz 4.593.977.338, raw_rad.npy ed ema_rad.npy 439.216.768 ciascuno, pose_stats.json 7.377, CSV 5.674.462.
- **`pose_stats.json`.** Data di modifica 12/11; ultimo accesso 26/12 alle 17:59, mentre alle 17:13 risultava 16:34. Oggi è stato letto almeno due volte; non ho identificato chi.
- **Pulizia di SCRATCH.** La guida CINECA, letta il 04/12, cancella i file «not accessed for more than 40 days». Con questo criterio il file non è esposto prima di febbraio; con la data di modifica lo sarebbe dal 22/12. Il criterio non è verificato, quindi il controllo del punto 6 resta.
- **Percorsi e repo.** `$WORK` vale `/leonardo_work/IscrB_WearUsFM`. `readlink -f` restituisce invariati sia quel percorso sia `wearusfm_campaigns`. Le due destinazioni non esistono. Il repo canonico è pulito (zero righe in `git status --porcelain`) e non ha riferimenti di deploy `pose_mae`.
- **Slurm.** Versione 25.05.9-BullSequana.2.3, `MinJobAge = 30 sec`, `OverTimeLimit = 3 min`, `KillWait = 180 sec`, `SelectTypeParameters = CR_CORE_MEMORY,CR_CORE_DEFAULT_DIST_BLOCK` (`NONE` sulla partizione).
- **Partizione e coda seriale.** `lrd_all_serial` ha `DefMemPerCPU = 3850`, nessun `MaxMemPerCPU` e `MaxTime` di 4 ore. La coda permette per utente 8 CPU, 30.800 MB, 2 job in esecuzione e 10 inviati.
- **Job seriale `TCNH-CPU-inventory-login13-20261120` (64931101)**, inviato il 20/11 alle 10:58. Ha chiesto 1 CPU e ne ha avute 2, contabilizzate 2. Il suo script (`cpu_inventory.sbatch`, SHA-256 `efda6a56…`, lo stesso registrato nello stato dell'ID) alla riga 10 stampa `SLURM_CPUS_PER_TASK` come `requested_cpus`: nel log vale `"1"` (`prove_aggiuntive.txt`). Non ho precedenti di job da 1 CPU con più di 2 GiB: il job da 30 GiB `SCALING-49046-archive-20261118` (65935308) aveva chiesto 2 CPU.
- **Ambiente del job**, con gli stessi moduli e lo stesso venv. Python 3.11.6, NumPy 1.26.4, numba assente: `events.py` ha già il ripiego senza numba. `scripts` è un pacchetto namespace con tre porzioni nel modulo cineca-ai, nessuna con `__init__.py`, `pose_mae` o `trajectory_pose`. La porzione del checkout, che ancora non esiste, dovrebbe venire prima: lo sbatch mette `$CODE_DIR` in testa al `PYTHONPATH` (riga 15). È una deduzione, non una misura. Nei file letti (`p1`, `p2`, `metadata`, `collect`, `verify`, `panel`, `events`) né io né il revisore abbiamo trovato funzioni che esistono solo in NumPy 2.
- **Quota e coda.** Quota WORK 902,9 GiB su 1 TiB alle 18:47. In coda, alle 18:47, nessun nostro job. I due job di DELTA, 412981 e 413349, sono `COMPLETED 0:0`.

**Sul Mac.** Lo SHA-256 del submitter condiviso è uguale a quello del commit. Nel ledger non c'è nessuna riga POSEMAE e non c'è nessuno stato salvato. Il contenuto del checkout è di 2.641 file per 145,1 MiB, contati dall'albero di `2f7ee729`. I test locali usano NumPy 2.3.5.

**Revisione indipendente.** Tre revisori in sola lettura hanno guardato metodo, catena di lancio e test, ognuno seguito da uno scettico che provava a confutarlo. Un altro scettico ha guardato la mia bozza.
- Ventisette rilievi, tutti confermati. Quattro hanno la gravità abbassata: C4, C5 e C8 da «prima del via» a minore, T-10 da minore a nit.
- Dei sei dubbi della mia bozza ne restano quattro (sezione «Confutati»).

Poi tre revisori hanno riletto la prima bozza di questa review contro le prove e hanno fatto 62 segnalazioni, in parte ripetute: 5 su due errori di fatto, 37 su imprecisioni e 20 sulla chiarezza. I due errori erano l'orario delle letture e la frase «`verify.py` non ha test».

Una seconda rilettura del testo corretto, con altri tre lettori, ha fatto 36 segnalazioni, anche queste in parte ripetute: 6 errori, 18 imprecisioni e 12 sulla chiarezza. Gli errori riguardavano quattro punti:
- il job da cui dipendeva REALPOSE-infer, che era il benchmark e non un checkout;
- che cosa controllano launcher, checkout, `collect` e `verify`;
- il mio ricalcolo nelle mutazioni, che gira solo per `p1.py` e `p2.py`;
- un titolo «Prima del via» sopra punti che vengono dopo il via.

Un controllo finale dei passaggi corretti e delle voci del registro, con due lettori, ha fatto 17 segnalazioni: 4 errori, 10 imprecisioni e 3 sulla chiarezza. Gli errori erano questi:
- nel comando dopo un rifiuto va tolto anche l'ID che segue `--dopo`;
- `collect.main` controlla lo SHA del checkout e non quello della ricevuta, che scrive lui;
- in C6 mancava il ricalcolo delle decisioni;
- nel registro C9 stava fra le cose per il prossimo pacchetto, mentre vale per questa raccolta.

Ho corretto tutto qui.

## Rilievi

### Prima del lancio

Sono i punti 1-6 del verdetto. Prima della richiesta di via: M-1 (punto 1), C1 e C7 (punto 2), lo spazio su WORK (punto 3) e C8 (punto 4). Dopo il via: C2 prima del deploy (punto 5) e le letture subito prima del checkout, con C5 (punto 6).

### Chiusi con le letture di oggi

| ID | Dubbio | Esito |
|---|---|---|
| C3 | Il job importa `scripts.*` come pacchetto namespace. Un pacchetto `scripts` dell'ambiente lo coprirebbe. | Nell'ambiente del job `scripts` è namespace. Ha tre porzioni nel modulo cineca-ai, con soli `release_notes`, `collect_model_urls.py`, `download_model_urls.py`, `fbcode_to_main_sync.sh`, `README.rst` e `readme-gen`. Nessuna ha `__init__.py`, `pose_mae` o `trajectory_pose`. Che la porzione del checkout venga prima è dedotto dal `PYTHONPATH` dello sbatch. Chiuso. |
| C4 | `collect.main` confronta un percorso risolto con quello scritto. | `readlink -f` restituisce invariati `$WORK` e `wearusfm_campaigns`: nessun link simbolico in nessun tratto. Chiuso. |
| T-12 | Le guardie dello sbatch su CPU e memoria non hanno precedenti. | Chiuso in parte. Per le CPU c'è la misura: un job da 1 CPU con 2 assegnate ha `SLURM_CPUS_PER_TASK = 1`. Per la memoria, `12288` è il valore che Slurm dà a `--mem=12G` e la partizione non ha `MaxMemPerCPU`, che farebbe salire le CPU. È una deduzione, non una misura. Il test che manca è nella tabella dei test. |

### Metodo

| ID | Gravità | Cosa | Rimedio |
|---|---|---|---|
| M-1 | minore | Giudizi di P2 sul pannello misto (punto 1). | Strada (a) o (b), scelta prima del via. |
| M-2 | minore | Le due varianti di B non sono appaiate fra loro: cambiano sia la calibrazione sia le finestre valutate. La loro differenza non misura soltanto l'ottimismo della stessa sessione. | Scriverlo nel rapporto. Un appaiamento completo non è possibile per costruzione. |
| M-3 | nit | In C «ten» corregge con 10 patch vere, ma la posa mantenuta usa solo la patch 6. | Leggere l'effetto dell'informazione da «ten» contro «one_matched», che hanno stessi punti e stesso riferimento. |
| M-4 | nit | `p2.json` porta `"regime": "A"`, ma tutte le correzioni usano la posa vera. | Un'avvertenza nel rapporto. Nel prossimo pacchetto un campo esplicito, per esempio `admissible_in_A=False`. |

### Procedura e raccolta

| ID | Gravità | Cosa | Rimedio |
|---|---|---|---|
| C5 | minore | `pose_stats.json` sta su SCRATCH e il job lo legge solo dopo aver creato la cartella d'uscita. Se il file manca, il job fallisce, e l'ID e il nome della campagna restano consumati. | Letture del punto 6. |
| C6 | minore | `verify.py` usa la funzione `verdict` del worktree in cui gira e gli intervalli salvati. Non legge `criteria_commit` né `bootstrap`. | Alla raccolta: ricalcolare sul Mac intervalli e `draw_sha256` dai valori per utente, come il 16/12, e da quegli intervalli le tre decisioni con le regole riscritte da `decisioni.md`. Poi controllare nella ricevuta `criteria_commit = b684ed12…`, `bootstrap` (unità utente, seme 20261221, 10.000 ricampionamenti; i percentili 2,5 e 97,5 si fissano nel ricalcolo), `split = val` e `official_test` falso. Con codice proprio, controllare anche la parità fra il MAE di P1 e quello dell'audit. Controllare anche che HEAD del worktree di `verify` sia lo SHA di rilascio, e prendere JOB_ID dal ledger e il digest della ricevuta dal log. Il ricalcolo sul Mac, con NumPy 2.3.5, controlla anche la prima esecuzione su Leonardo, con NumPy 1.26.4. |
| C7 | minore | Il documento non dice cosa fare dell'analisi in coda se il checkout fallisce. | Regola del punto 2. |
| C8 | minore | La richiesta di via deve dichiarare costo, voce di budget e residuo. | Punto 4. Nel consuntivo, `AllocCPUS` e `billing` da sacct. |
| C9 | nit | Se il job viene ucciso durante la lettura, nella cartella d'uscita restano link simbolici ai 5,47 GB di ingressi. | Non copiare mai la cartella intera. Dopo un'uccisione non c'è nulla da raccogliere (manca la ricevuta); negli altri casi si copiano per nome i quattro file `audit.json`, `p1.json`, `p2.json` e `receipt.json`. |
| C10 | nit | Le guardie dello sbatch falliscono senza messaggio. | Nel prossimo pacchetto stampare i valori prima delle guardie. Per questo rilascio non cambiare nulla. |

### Test: per il prossimo pacchetto

Per i calcoli e i controlli in Python nessuna di queste lacune nasconde un errore nel codice di oggi: lo mostrano le mutazioni e la lettura del codice. Per le guardie dello sbatch vale la riga T-12 sopra, in parte dedotta. Da aggiungere:

| ID | Gravità | Test mancante |
|---|---|---|
| T-01 | minore | C: limite inferiore esattamente 11 e delta contro FM = 0 |
| T-02 | minore | Un caso con il limite superiore appena sopra la soglia: 10,5 in B, 10 nell'oracolo e in C |
| T-03 | minore | P2 con 15 utenti che controlli intervalli e delta |
| T-04 | minore | Il «per giunto» e la mediana nell'oracolo e in B |
| T-05 | minore | La lunghezza del prefisso in C |
| T-06 | minore | Quali voci possono avere un giudizio |
| T-07 | minore | Supporto parziale e gruppi di oltre 128 finestre in B |
| T-08 | minore | L'ordine della gerarchia |
| T-09 | minore | Quattro dei sei controlli di `_check_parity`: supporto, parità del MAE con l'audit, insieme degli utenti, `elements` per utente |
| T-10 | nit | Le quattro guardie di `collect.main` oltre a quella del rilascio: checkout, uscita, commit e nome del job |
| T-11 | minore | `verify.py` ha un caso positivo e tre negativi (job, digest degli artefatti, digest della ricevuta). Mancano i casi negativi sul ricontrollo delle decisioni, su split e `official_test` e sullo stato del piano |
| T-12 | minore | Nessun test esegue le guardie d'ambiente dello sbatch (righe 4-8) |
| T-13 | nit | I campi account, log ed export del comando |

### Confutati

La mia bozza aveva sei dubbi miei (D1-D6). Quattro sono confermati e stanno sopra: costi (D2), `pose_stats.json` (D3, cioè C5), spazio su WORK (D4) e commit di rilascio (D5, cioè C2). Questi due sono confutati.

- **D1.** Nella bozza avevo scritto che «quattro finestre di 4 s» nel documento di esecuzione era impreciso. Non lo è: le finestre durano 4 s, il ritaglio di 3,7 s è dichiarato altrove, e i 14,8 s etichettati sono corretti.
- **D6.** Nella bozza avevo scritto che la docstring di `verify.py` prometteva più di quanto faccia. Non è così: parla di conteggi, e i conteggi li verifica. Il ricalcolo degli intervalli resta un'aggiunta utile alla raccolta (C6).

## Prove

Nella cartella [`claude_review_pose_mae_p1p2_20261226_prove/`](claude_review_pose_mae_p1p2_20261226_prove/):
- letture di Leonardo: `leonardo_ingressi.txt` (17:13), `leonardo_slurm.txt` (18:07), `leonardo_ambiente.txt` (18:13) e `leonardo_letture_comandi.txt` (18:47, con i comandi);
- letture del Mac: `mac_letture_comandi.txt` e `uscita_supporto_metadati.txt`;
- ricalcolo e mutazioni: `controllo_indipendente_v2.py` con `uscita_controllo_v2.txt`, e `mutazioni_v2.py` con `uscita_mutazioni_v2.txt`;
- prima versione dei controlli, superata dalla seconda: `controllo_indipendente_p2.py`, `controllo_indipendente_p1_gerarchia.py` e `mutazioni.py`, con le loro uscite;
- suite: `uscita_suite_v2.txt`, con il comando, i 15 file e i conteggi per i cinque file del pacchetto (`uscita_suite.txt` è la prima esecuzione);
- estratti: `ledger_estratto.txt`, `gpt_f3b70dc2_registro.txt` (regola dello spazio del 18/12) e `gpt_0b16a9fb_registro_riga187.txt` (conto di GPT del 26/12);
- `prove_aggiuntive.txt`: la riga 10 dello script del job da 1 CPU, il suo SHA-256, la sua riga del ledger, la ricerca fra i 120 lanciatori `.sbatch` e le righe d'import degli altri tre lanciatori della posa;
- esiti dei revisori, delle due riletture e del controllo finale: `esiti_workflow_leggibili.txt`, `esiti_factcheck_leggibili.txt`, `esiti_rilettura2_leggibili.txt` ed `esiti_controllo_finale_leggibili.txt`.
