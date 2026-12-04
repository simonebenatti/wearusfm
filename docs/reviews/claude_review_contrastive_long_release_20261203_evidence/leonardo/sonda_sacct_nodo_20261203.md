# Prova di sola lettura: `sacct` da un nodo di calcolo (03/12/2026)

**Stato: preparata, non inviata.** Serve il via di Simone su questo job. Questo file fissa la regola di lettura prima
della misura. La review `8e5514c0` non cambia. La prova non blocca e non autorizza nulla della campagna.

## Perché

- Ogni continuazione della campagna (`CONTRAST-LONG-<braccio>-19618-20261203`), all'avvio, chiede a `sacct` dal nodo di
  calcolo lo stato della propria prima fase: un tentativo, limite di 30 secondi. Se la riga non è esattamente
  `<id>|<nome>|COMPLETED|0:0` il training non parte (`scripts/release/contrastive_long_jobs.py`, `first_phase_pins`,
  righe 164-167 al commit `d58b12f0`). Le prime fasi a 5.000 non fanno questa lettura (riga 202: solo
  `endpoint == 19618`).
- Nei file della release e nel launcher dei training è l'unica riga che esegue `sacct`; in `src/` non ce ne sono
  (`../controlli/cerca_sacct_nel_codice.out.txt`).
- Che cosa cambia l'ambiente prima di quella lettura (stesso file): il launcher (`module purge`, due `module load`,
  `source` del venv, `export`: tutto riprodotto nella sonda) e `lib_code_dir.sh` (`cd` nel checkout, `PYTHONPATH` e
  variabili `WEARUSFM_CODE_*`: non riprodotti; lettura mia: non contano per `sacct`). Nel codice Python che gira nello
  stesso processo prima della lettura (`scripts/release`, `scripts/contrastive_prepare.py`, `src/`) una ricerca per
  pattern non trova scritture di `os.environ`: 0 righe. Sul login, l'import di torch non cambia alcuna variabile
  d'ambiente e la lettura riesce anche dopo (`letture7_ambiente_python_20261203.out.txt`).
- Il commit in esecuzione è `08f92811` (binding della chat di lancio): ha come unico genitore `d58b12f0`, aggiunge solo
  `release_binding.json`, e controllore, launcher e `lib_code_dir.sh` sono identici
  (`../controlli/commit_in_esecuzione.out.txt`).
- Una continuazione fermata da questa lettura non si ferma in modo pulito: la cartella `control/<cella>` è già creata
  (riga 294), l'errore viene raccolto (righe 307-312) e `preserve()` crea l'archivio `<braccio>/19618` con la ricevuta
  `FAILED_REQUIRES_REVIEW` (righe 240, 247, 264 e 320). La stessa cella non riparte finché esistono quelle cartelle
  (righe 284-285: «inspect it; no implicit retry»). Servirebbero ispezione, decisione e un'altra attesa in coda.
- Dal login `sacct` risponde. Da un nodo di calcolo non l'abbiamo mai provato: è il rischio 1 della review.
- Simone, 03/12, alla mia domanda «Faccio la prova di sola lettura di sacct da un nodo durante la prima fase a 5.000?»:
  «Sì, falla».

## Perché non via ssh, come l'avevo descritta

- La prova descritta nella review era: dal login, `ssh <nodo del job>` e lo stesso `sacct`.
- La FAQ di CINECA («Can I login with ssh inside a compute node?», <https://docs.hpc.cineca.it/faq.html>) dice che
  l'ssh verso un nodo è possibile solo con un proprio job in esecuzione su quel nodo e che su Leonardo, anche in quel
  caso, è «now mandatory to have a pair of SSH keys generated inside Leonardo cluster», con la chiave pubblica in
  `~/.ssh/authorized_keys`.
- Letture del 03/12 alle 20:36 (`letture5_ssh_nodi_20261203.out.txt`): su Leonardo `~/.ssh` è vuota (righe 24-26); per
  `lrdn3000`, letto con `ssh -G` senza alcuna connessione, il client ha `hostbasedauthentication no` (riga 15).
- Lettura mia: secondo la FAQ, senza una coppia di chiavi generata su Leonardo l'accesso al nodo può essere negato. Non
  l'ho provato: **nessuna connessione ai nodi è stata tentata.**
- Creare una coppia di chiavi e `authorized_keys` nella home di Leonardo è una credenziale nuova e permanente. Il «Sì,
  falla» non la copre: non l'ho fatto.
- Alternativa scartata: `srun --jobid=<prima fase> --overlap` dal login. Non chiede chiavi né un job nuovo, ma aggiunge
  un passo dentro un job di produzione della campagna: non approvato, non lo propongo.

## La prova proposta: un job piccolo senza GPU

- Script: `sonda_sacct_nodo_job.sbatch` (questa cartella), 113 righe, sha256
  `fdd27402e27306a9dead0c343b0766fe72b39eb519e76e345951c800d8e8a943`.
- Risorse: `boost_usr_prod`, QOS `boost_qos_dbg`, 1 nodo, 1 core, 2 GB, limite 5 minuti, nessuna GPU.
- Che cosa fa, su un job già concluso della linea 3 (65366639, `CONTRAST-CN-RESTART545-20261121`, eseguito il 27/11
  dalle 16:18 alle 16:24; riga letta dal login il 03/12 alle 20:36:
  `65366639|CONTRAST-CN-RESTART545-20261121|COMPLETED|0:0`, `letture5` righe 54-57):
  - **Q2, per prima**: carica lo stesso ambiente del launcher dei training (`module purge`, `profile/deeplrn`,
    `cineca-ai/4.3.0`, `$WORK/venv_wearusfm`, gli stessi `export`) e fa la lettura con la stessa riga Python del
    controllore (`subprocess.check_output([...], text=True, timeout=30).strip().split("|")`). È la prima chiamata a
    `sacct` del job, come in una continuazione vera. **È la lettura che decide l'esito.**
  - **Q1, dopo**: `sacct -X -n -P -j 65366639 -o JobIDRaw,JobName,State,ExitCode` da bash, nell'ambiente del job così
    com'è, limite 30 secondi. Serve solo a capire un eventuale fallimento di Q2.
  - stampa la riga `ESITO_SONDA=…` e solo dopo, come diagnostica, la configurazione dell'accounting vista dal nodo
    (nessun indirizzo nel log).
- Che cosa non fa: non usa GPU, non invia e non cancella job, non tocca le cartelle della campagna, non scrive nel
  venv. Scrive solo il proprio log, `$SCRATCH/wearusfm_runs/logs/SONDA-SACCT-NODO-20261203_<jobid>.out`, e un file
  temporaneo per lo stderr di Q1, cancellato subito dopo Q1.
- Il job esce con 0 qualunque sia l'esito: `COMPLETED` non vuol dire A. Durata: sul login lo script intero ha
  impiegato 3 secondi; con ogni comando al proprio limite, 2 minuti e 20 secondi più il caricamento dei moduli (stima
  mia), sotto il limite di 5. Se il job arrivasse al limite senza stampare l'esito, vale N.
- Costo massimo: 1 core per 5 minuti = 0,083 ore locali; **0 GPU-ore**. È fuori dal tetto di 131 GPU-ore, firmato per i
  sei training. Saldo del progetto alle 18:24 (review, riga 262): 1.354.182 ore locali consumate su 2.000.000 (ne
  restano 645.818).
- `sbatch --test-only`, rifatto alle 20:36 sullo script definitivo, ha convalidato la richiesta senza GPU (uscita 0;
  nessun job creato, verificato in coda e in accounting: `stima_scheduler_20261203.out.txt`). Non è un invio vero.
  Dal 01/09, fra i nostri 450 job su `boost_usr_prod` (esclusi quelli di altri progetti: `mona_`, `evalf_`, `evalb_`,
  `t1_`, `t2_`), nessuno era richiesto senza GPU (`letture5` righe 51-52): non ci sono precedenti.

### Invio

- Lo invio io (chat della review) con il submitter comune, campagna `sonda-sacct-nodo-20261203`, separata da
  `contrastive-long-20261203`. Prima dell'invio avviso la chat di lancio: la sonda aggiunge una voce al ledger comune
  e occupa, finché non finisce, uno dei 4 posti d'invio per utente della QOS di debug e, mentre gira, uno dei 2 posti
  di esecuzione (`letture5` riga 47); alle 20:36 in debug avevamo 0 job (riga 74).
- Comando, dalla radice del worktree pulito, fermo a un commit pubblicato che contiene questa nota e lo script:

  ```
  python3 scripts/submit_job.py --id SONDA-SACCT-NODO-20261203 --agente claude --campagna sonda-sacct-nodo-20261203 \
    --gpu-ore 0 --ssh "ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo" \
    --script-stdin docs/reviews/claude_review_contrastive_long_release_20261203_evidence/leonardo/sonda_sacct_nodo_job.sbatch \
    -- --no-requeue --export=ALL,EXPECTED_SHA=<SHA completo, 40 caratteri minuscoli, del commit da cui invio>
  ```

- Quello SHA non può stare in questo file, che il commit contiene: lo scrivo nel messaggio a Simone e nella voce di
  registro dell'invio. `EXPECTED_SHA` nella sonda serve solo alla stampa e al campo `codice_sha` del ledger. L'identità
  vera di ciò che parte è `script_stdin_sha256` nello stato del submitter: dopo l'invio controllo che sia uguale
  all'sha256 scritto sopra e che `codice_sha` sia valorizzato.
- Subito prima dell'invio controllo la connessione con una lettura (`squeue`). I certificati ssh del 03/12 scadono alle
  21:26:24 e alle 21:58:05 (lettura mia sul Mac con `ssh-keygen -L`, non allegata: il certificato non entra nel
  repository): dopo, per inviare serve il rinnovo di Simone.
- In tutto al massimo due chiamate a `sbatch` per questo ID: l'invio e, in uno solo dei due casi qui sotto, un
  reinvio. Se anche il reinvio non va a buon fine mi fermo e lo riferisco a Simone. Casi decisi in anticipo:
  - **Rifiuto esplicito della forma senza GPU**: stato `rifiutato` (nessun job creato) e lo stderr di `sbatch`
    registrato dal submitter contiene `gpu` oppure `gres`, senza distinguere maiuscole e minuscole. Un solo reinvio
    dello stesso ID con una GPU:

    ```
    python3 scripts/submit_job.py --id SONDA-SACCT-NODO-20261203 --agente claude --campagna sonda-sacct-nodo-20261203 \
      --gpu-ore 0.084 --dopo-rifiuto --ssh "ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo" \
      --script-stdin docs/reviews/claude_review_contrastive_long_release_20261203_evidence/leonardo/sonda_sacct_nodo_job.sbatch \
      -- --no-requeue --gres=gpu:1 --export=ALL,EXPECTED_SHA=<lo stesso SHA>
    ```

    Costo massimo: 0,084 GPU-ore (5 minuti, arrotondato per eccesso) e 0,67 ore locali (1 GPU su 4 = un quarto di nodo
    = 8 core equivalenti per 5 minuti, secondo la regola di addebito di CINECA,
    <https://docs.hpc.cineca.it/hpc/hpc_intro.html>, «Billing policy»).
  - **Qualunque altro rifiuto di `sbatch`** (stato `rifiutato` con un altro messaggio: QOS, account, limiti): nessun
    reinvio; mi fermo e lo riferisco a Simone.
  - **Risposta ambigua** (errore o timeout di ssh, certificato scaduto, risposta di `sbatch` non leggibile: stato
    `ambiguo`): nessun rilancio. Riconciliazione con la stessa opzione `--ssh` dell'invio:
    `python3 scripts/submit_job.py --riconcilia SONDA-SACCT-NODO-20261203 --ssh "ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo"`,
    la prima volta almeno 10 minuti dopo il tentativo e la seconda almeno 10 minuti dopo la prima. Se trova il job,
    lo stato diventa `sottomesso` e si aspetta quello. Solo se `--stato` dà `assente`, lo stesso ID si reinvia una
    volta con il comando d'invio più `--dopo-assenza-verificata` (prima di `--`).
- **Job accettato che non parte**: finché è in coda non c'è alcun esito. Leggo il motivo dell'attesa con `squeue`. Se
  alle 12:00 del 04/12 è ancora in coda lo riferisco a Simone, che decide se cancellarlo: io non cancello nulla da
  solo.
- **Aggiornamento del 04/12/2026, scritto prima dell'invio.** Il via di Simone su questo job è arrivato il 04/12 verso
  le 15:40 («Sì, invia il job»): il termine delle 12:00 del 04/12 era già passato e i certificati ssh erano scaduti,
  quindi l'invio avviene dopo il rinnovo di Simone. Il termine diventa la scadenza del certificato rinnovato (dura 12
  ore): riferisco a Simone lo stato del job alla fine del turno in cui lo invio e lo seguo finché il certificato è
  valido; se a quel punto è ancora in coda glielo riferisco, e decide lui se lasciarlo o cancellarlo. Dopo la scadenza
  non posso leggere nulla senza un altro rinnovo. Cambia solo quando riferisco: comando, casi decisi in anticipo,
  script e regola di lettura restano quelli scritti il 03/12. Le stime dello scheduler qui sotto sono del 03/12 e non
  valgono più come previsione; le letture rifatte subito prima dell'invio sono in
  `letture9_prima_dell_invio_20261204.sh` e nella sua uscita.
- **Secondo aggiornamento del 04/12/2026, scritto prima dell'invio: una restrizione.** Il via di Simone nomina la forma
  senza GPU («1 core, 5 minuti, 0 GPU-ore»). Il reinvio con una GPU descritto sopra, nel caso del rifiuto esplicito della
  forma senza GPU, non lo eseguo da solo: mi fermo, lo riferisco a Simone e lo faccio solo con il suo via. Gli altri
  casi restano come scritti. Rilievo del controllo indipendente fatto prima dell'invio
  (`../verifica_sonda/esito_controllo_prima_invio_20261204.json`).

### Stime dello scheduler (stime, non garanzie)

- Sonda in QOS di debug: richiesta di prova delle 20:36:43, partenza stimata il 04/12 alle 05:38:44, cioè 9 ore e 2
  minuti dopo (`stima_scheduler_20261203.out.txt`). Con la QOS `normal` la stima era il 10/12 alle 21:50:44. Il 27/11
  il job di riferimento, in debug, era partito nello stesso secondo dell'invio (`letture5` riga 57).
- Forma dei training (1 nodo, 32 core, 4 GPU, 240 GB, 2 ore e 55, QOS `normal`): richiesta di prova delle 20:08:35,
  partenza stimata il 10/12 alle 22:57:37 (`stima_scheduler_training_20261203.out.txt`).
- Stato della campagna alle 20:21 (`letture6_coda_campagna_20261203.out.txt`): checkout 66101553 `COMPLETED 0:0`; le
  tre prime fasi 66101775 (C0), 66101777 (CN) e 66101801 (CR), inviate dalla chat di lancio fra le 20:15:51 e le
  20:15:56, sono in attesa per priorità. La colonna della partenza stimata di `squeue` riporta l'ora stessa della
  lettura: non è una stima utilizzabile.

## Regola di lettura, fissata prima della misura

L'esito è **solo** la riga `ESITO_SONDA=A`, `B` oppure `N` stampata dal job. Se quella riga manca (job non partito,
ucciso, log assente), l'esito è N, qualunque cosa dicano le righe di Q1 e Q2. Decide Q2; Q1 è un indizio.

| Esito | Quando | Che cosa ne segue |
|---|---|---|
| **A** | Il job gira su un nodo `lrdn*` di `boost_usr_prod` e Q2 legge esattamente la riga attesa | Da un nodo di calcolo, nell'ambiente dei training, la lettura del controllore riesce. Il rischio 1 si riduce a un'interruzione momentanea dell'accounting proprio all'avvio di una continuazione. Le accortezze della review restano come sono. Se Q1 è diversa lo riferisco insieme all'esito |
| **B** | Il job gira su un nodo `lrdn*` di `boost_usr_prod`, Q2 è stata eseguita e in quel momento non ha letto la riga attesa: errore di `sacct`, `sacct` assente, nessuna risposta in 30 secondi, riga diversa o vuota | La lettura del controllore, dal nodo, in quel momento non è riuscita. Avviso subito Simone, GPT e la chat di lancio. Per me, revisore: nessuna continuazione va inviata finché la causa non è chiarita; se la causa è nel codice o nell'ambiente serve una correzione di GPT, rivista. Le prime fasi a 5.000 non sono toccate. Indizi: se l'errore stampato da Q2 è un timeout o un errore di connessione e Q1 è uguale, vale come interruzione momentanea; con un altro errore e Q1 uguale, il problema è probabilmente nell'ambiente dei training; Q1 diversa = nodo o accounting (rete, `sacct` assente con uscita 127, riga diversa), e la causa si legge nelle righe uscita, stdout e stderr di Q1. Se è un difetto stabile o un'interruzione momentanea lo può dire solo una ripetizione: ID nuovo, decisione nuova di Simone |
| **N** | Manca la riga `ESITO_SONDA`; oppure il job non è su un nodo `lrdn*` di `boost_usr_prod`; oppure Q2 non è stata eseguita o non è arrivata in fondo, perché i moduli o il venv non si caricano, Python non parte o viene ucciso | La prova non dice nulla sulla lettura del controllore. Se i moduli, il venv o Python non partono lo segnalo comunque subito: è lo stesso ambiente del launcher dei training. Resta come protezione l'accortezza C-2 (prima continuazione da sola). Un'eventuale ripetizione è una decisione nuova di Simone, con un ID nuovo |

Casi rari, che si riconoscono dal log e che riferisco come tali: un'uscita da segnale (128+n) durante Q2 dà N anche se
la lettura era partita; un'eccezione di Python che non viene da `sacct` (per esempio un `fork` fallito) dà B, e il nome
dell'eccezione è nella riga `errore:`.

Che cosa la prova non dice, in ogni caso:

- vale per un nodo e per un momento. Un A non copre un'interruzione dell'accounting proprio all'avvio di una
  continuazione (il controllore fa un solo tentativo). Un'interruzione momentanea all'ora della sonda dà B anche se il
  servizio è normalmente raggiungibile;
- il job di prova ha 1 core e la QOS di debug; le continuazioni hanno 32 core, 4 GPU, la QOS `normal` e
  `--signal=B:USR1@180`, sulla stessa partizione. Lettura mia: queste differenze non cambiano la raggiungibilità
  dell'accounting, ma non è misurato;
- altre differenze dal launcher vero: la sonda non usa `set -e`; non chiama `code_dir_setup` (niente `cd` nel
  checkout, niente `PYTHONPATH`: la lettura parte da `/`); non fa prima la chiamata `scontrol show job` del
  controllore (riga 292) né gli import del progetto e di torch. Sul login l'import di torch non cambia l'ambiente
  (`letture7`); da un nodo non è misurato;
- legge un job concluso il 27/11; una continuazione legge la propria prima fase, conclusa da poco, e un record appena
  chiuso può arrivare in ritardo all'accounting. Questo caso lo copre l'accortezza C-1 della review (mai `--dopo`;
  continuazione preparata solo dopo aver letto `COMPLETED|0:0` dal login), non la sonda.

Rapporto con la campagna: la sonda non tocca le prime fasi, già in coda, e non cambia le accortezze. Se una prima fase
finisse prima dell'esito della sonda, C-1 e C-2 restano come sono.

## Prova generale sul login, in sola lettura (non è la misura)

- Alle 20:36:40 ho eseguito lo script definitivo (stesso sha256) sul nodo di login, come normale script bash: nessun
  `sbatch`, nessun job, nessun file scritto su Leonardo (`prova_generale_login_20261203.sh` e `.out.txt`).
- Con la bash 4.4, gli strumenti GNU, i moduli e il venv veri: Q2 legge la riga attesa in 0,297 secondi, Q1 in 272
  millisecondi, e l'esito stampato è `ESITO_SONDA=N` («il job non è su un nodo di calcolo di boost_usr_prod»), come la
  regola prevede fuori da un nodo di calcolo. Durata totale 3 secondi.
- Che cosa dice: dal login, nell'ambiente dei training (`cineca-ai/4.3.0` e venv), la lettura del controllore riesce;
  i moduli e il venv non rompono `sacct`. Che cosa non dice: se `sacct` risponde da un nodo di calcolo. Quello lo può
  dire solo il job.

## Prove a secco, sul Mac

- Job: 19 scenari con comandi finti (`../prova_a_secco/prova_sonda_job.sh`, uscita in `prova_sonda_job.out.txt`): 3
  esiti A, 7 esiti B, 9 esiti N, come da regola; il job esce con 0 in tutti e 19. Limite: gira con bash 3.2 e gli
  strumenti BSD del Mac, non con bash e gli strumenti GNU di Leonardo: prova la logica, non la compatibilità. La
  compatibilità l'ha mostrata la prova generale sul login, per il percorso in cui tutto funziona.
- Invio: registro temporaneo e ssh finto (`../prova_a_secco/prova_invio_sonda.sh`, uscita in
  `prova_invio_sonda.out.txt`): invio accettato; secondo invio con lo stesso ID rifiutato senza chiamare ssh; rifiuto di
  `sbatch` seguito dal reinvio con `--dopo-rifiuto`, `--gres=gpu:1` e `--gpu-ore 0.084`. Il messaggio di rifiuto della
  prova è inventato: mostra come il submitter classifica la risposta, non che cosa risponderà Leonardo. Il registro
  comune non è stato toccato (978 cartelle e stessa impronta del ledger prima e dopo, nessuna voce `SONDA-`).

## Rilettura indipendente

- Primo giro, quattro lettori in sola lettura (fedeltà al controllore, script, invio e fatti, nota) sulla prima
  versione: 31 rilievi (2 bloccanti, 17 minori, 12 note), in `../verifica_sonda/esito_lettori.json`.
- Secondo giro, tre lettori in sola lettura (script contro regola, nota contro evidenze, correzioni e invio) sulla
  versione corretta: nessun percorso in cui lo script stampa un esito diverso dalla regola; 20 rilievi (1 bloccante, 8
  minori, 11 note), in `../verifica_sonda/esito_lettori_secondo_giro.json`. Il bloccante era una frase di questa nota
  più forte della sua evidenza («non modificano l'ambiente»), ora riscritta.
- Le correzioni, una per rilievo, sono in `../verifica_sonda/correzioni.md`. Dopo il secondo giro non c'è stata una
  terza rilettura: ho rifatto io le prove a secco, la prova generale sul login e le letture.
