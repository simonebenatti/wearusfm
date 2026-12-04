# Linea 3 · Release dei training RMS100/fast125

Simone ha firmato l’accettazione del rilievo CN, la ripresa comune e il tetto dei sei training. Questo pacchetto entra in esecuzione dopo la review di Claude sull’intero commit. La chat Claude **«0- leggi le tabelline»** è l’operatore unico dal checkout fino all’archiviazione. [Decisioni e pin della firma](../results/infra/contrastive_targets_20261118/training_release_20261203/decisions.json)

## Confronto e copertura delle evidenze

Tre bracci 30M, T100-G, stesso seme, flusso di dati, schedule e batch globale 32. JEPA spento. C0 usa ancore e posa, CN aggiunge InfoNCE con λ = 0,11847082, CR aggiunge Rank-N-Contrast con λ = 0,32885281. Tutti usano il profilo bf16 math con TF32 spento. I pesi effettivi cambiano secondo la rampa già calibrata. I sei file di ricetta si ricostruiscono dal pacchetto storico e sono verificati byte per byte. [Ricette e SHA](../results/infra/contrastive_targets_20261118/training_proposal_20261202/plan.json)

| Braccio | Ripresa ordinaria CUDA al fork 544 | Backward preparatorio, CUDA al fork 544 | Domanda per il passo 5.001 |
|---|---|---|---|
| C0 | Il preflight prevedeva il solo continuo. | Nessuna misura storica. | Prima misura della ripresa su GPU. Il riferimento per i gruppi è il suo passo 5.000. |
| CN | Quattro primi momenti del proiettore oltre l’1%. Le due riprese sono identiche tra loro. | A 576 recupera tutti i tensori scientifici del continuo nel diagnostico. | Il codice di produzione ricostruisce i gruppi sul nuovo batch e preserva il confine? |
| CR | Scarto massimo 0,604%, entro la soglia storica. Gli stati differiscono. | Nessuna misura storica. | Verifica diretta sulla prima continuazione di produzione. |

L’evidenza di produzione su CPU proviene da un modello piccolo con quattro processi Gloo. La prima misura su Leonardo al confine 5.000→5.001 sarà quella di ogni braccio. Mancando tre continui di produzione fino a 19.618, il risultato verifica i controlli indicati sotto e la comparabilità della ricetta alle dosi concordate. [Diagnostico CN](reviews/contrastive_cn_restart_science_20261202.md)

### Regole di lettura fissate prima dei job

| Controllo | Misura | Conseguenza |
|---|---|---|
| **O-A · gruppi DDP** | Subito dopo il backward reale del 5.000 e del 5.001, prima di AdamW, ogni rank legge i gruppi dal reducer nativo. Registra ordine, identificativo, nome, offset e dimensione dei parametri e byte del gruppo. Si richiedono quattro ricevute concordi e tutti i 270 parametri. Per CN e CR si controllano anche indici e dimensioni contro le quattro tracce storiche del continuo. | Un disaccordo fra rank o fra le due fasi ferma il braccio prima del relativo aggiornamento. Il confronto con le tracce storiche di CN e CR avviene alla chiusura del job. In caso di differenza si conserva il materiale per la diagnosi. |
| **O-B · prima della continuazione** | Si confrontano in ordine gli aggiornamenti 1–576 di ciascun braccio col **proprio** benchmark autenticato. Esatti i valori binari dei campi di gradiente salvati, inclusi clipping, proiettore, norme per obiettivo e coseni quando previsti. Sono 2.086 confronti per braccio. Dose, presenza dei campi, valori finiti e ordine devono coincidere. | Il primo scarto identifica passo e campo, blocca la continuazione di quel braccio e conserva la prima fase. Nessuna tolleranza determinata dopo la misura. |
| **O-C · chiusura a 19.618** | Il riepilogo deve registrare `checkpoint_step=5000` e `applied_before_update=5001`. Ognuna delle quattro ricevute deve indicare rank, braccio, passo, 14 voci di confine coincidenti prima e dopo e assenza di errori. Si controllano anche dose, stato della coda, checkpoint e profilo numerico. | Il solo stato COMPLETED di SLURM è insufficiente per accettare il risultato. Una ricevuta assente o discordante produce un esito da rivedere. |

**Come leggere C0.** Nel benchmark l’osservatore a peso zero si attiva a 128 e 256. Le ricevute registrano il ripristino dello stato vivo su quattro rank. Nei tre benchmark norma e clipping coincidono in 256 aggiornamenti su 256, con prima divergenza fra i bracci a 257, all’attivazione della rampa. In produzione C0 gira senza quell’osservatore. Se O-B passa, fra 129 e 576 non si rileva alcun effetto nei campi di gradiente confrontati. Uno scarto localizza il primo aggiornamento divergente, ma da solo non ne identifica la causa. Le loss loggate hanno già mostrato differenze fra CN_A e CN_B in 219 valori su 9.318 con checkpoint identici. [Osservazioni storiche C0](../results/infra/contrastive_targets_20261118/benchmark_execution_20261121/C0/zero_weight_parity.json)

### G-1 · Quando un controllo ferma un solo braccio

Regola di lettura del 4 dicembre, scritta senza consultare metriche o esiti dei training lunghi. Le tre continuazioni hanno prerequisiti indipendenti. Se O-A o O-B fallisce nella prima fase, l’operatore archivia l’esito e ferma la continuazione di quel braccio. Gli altri due proseguono ciascuno appena la propria fase a 5.000 risulta `COMPLETED 0:0`, con archivio, impronte, O-A e O-B verificati. Se O-A o O-C fallisce nella continuazione, si esclude l’endpoint a 19.618 di quel braccio. La posa a 5.000 rimane utilizzabile a titolo descrittivo per i bracci che avevano validato quella fase. Un avviso da O-B anticipato segue la procedura del revisore: si segnala a Simone e a GPT e si attende il controllo di fine fase. Un file di metriche ancora corto è atteso durante il training.

La lettura a tre a 19.618 richiede tre endpoint validi alla stessa dose. Con un braccio mancante si registra **confronto a tre incompleto**. L’unico contrasto residuo ha valore descrittivo: CN–C0 se manca CR, CR–C0 se manca CN, CN–CR se manca C0. In quest’ultimo caso il beneficio rispetto alla base resta indeterminato. Per la coppia disponibile si mantengono endpoint, margini, appaiamento e intervalli simultanei della famiglia originale di nove confronti. Nessuna promozione o classifica fra i tre, imputazione, sostituzione con checkpoint a dose diversa o riduzione della famiglia statistica. Con meno di due endpoint validi alla stessa dose si riportano solo osservazioni per braccio. Questa lettura si applica a eventuali valutazioni a valle autorizzate separatamente. [Piano statistico registrato](../results/infra/contrastive_targets_20261118/plan.json)

Se la verifica dimostra che un prerequisito condiviso è compromesso (per esempio un diverso SHA del checkout o un dato comune con impronta errata), l’operatore sospende gli invii che ne dipendono e coinvolge GPT e Simone. Un singolo esito negativo su un braccio, da solo, attiva la regola locale. Restano validi gli ID monouso e il tetto firmato. Il riferimento per l’esecuzione delle celle è il checkout di deploy `08f92811`.

## Quali evidenze ammette questa release

Il controllo è specifico della campagna `contrastive-long-20261203`, di quei tre bracci e di quelle due dosi. Sono pubblicati gli inventari ordinati con SHA per ciascun file, i digest aggregati del codice misurato e di quello proposto per l’esecuzione, l’inventario intermedio del candidato del 2 dicembre e le differenze fra le tre versioni. Il commit sottoposto a Claude copre anche il costruttore dei comandi, i lettori e il controllo della review. [Inventari e differenze](../results/infra/contrastive_targets_20261118/training_release_20261203/source_bridge.json)

Il lettore autentica audit e accounting, calibrazione e relativi tre file, coorte, input, tre benchmark, budget e firma. Richiede il rapporto originale del preflight con il solo rilievo CN, i quattro `exp_avg` 266–269 nelle due coppie continuo/ripresa, le repliche A/B identiche, CR entro i limiti e zero voci inconclusive. Il rapporto grezzo del diagnostico `SUPPORTED` proviene da `337f495f00602da4e76a15f05e5cf62be2371e49` sul ramo di Claude. La copia compressa nel pacchetto si verifica sui byte decompressi, SHA-256 `9672c8ecb83b5590e4ce14e577aebda322ac6754b7f52670ab8719e395795ccb`. Il preflight originale resta `FAILED_REQUIRES_REVIEW` anche dopo la firma. [Controllo delle evidenze](../scripts/release/contrastive_long_evidence.py)

## Matrice, archivio e recupero

| Cella | Tempo SLURM | Limite trainer in secondi | Requisito |
|---|---:|---:|---|
| Checkout comune | 00:04:00 | — | Review del pacchetto e relativo commit pubblicati |
| C0-5000 / C0-19618 | 02:55:00 / 08:10:00 | 10.200 / 29.100 | Checkout / esito verificato di C0-5000 |
| CN-5000 / CN-19618 | 02:50:00 / 08:05:00 | 9.900 / 28.800 | Checkout / esito verificato di CN-5000 |
| CR-5000 / CR-19618 | 02:50:00 / 07:55:00 | 9.900 / 28.200 | Checkout / esito verificato di CR-5000 |

Il checkout richiede 4 CPU e 2 GiB. Ogni training richiede un nodo, quattro GPU, 32 CPU e 240 GiB. Il controller verifica l’allocazione effettiva con `scontrol`. I 300 secondi di margine per fase sono distinti dai sei minuti contabili per allocazione del preventivo. Il tempo effettivo della copia su WORK viene registrato. Proiezione 85,26 GPU-ore e 682,07 ore locali. Richiesta firmata 131 e 1.048,27. Inviluppo contabile 133,40 e 1.067,87. [Preventivo dettagliato](../results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json)

Le cartelle di esecuzione sono `$SCRATCH/wearusfm_runs/contrastive_targets_long_20261203/runs/BRACCIO` e `control/CELLA` sotto la stessa radice. Ogni fase copia checkpoint, riepilogo, config, metriche e ricevute su `$WORK/wearusfm_runs/archive/contrastive_targets_long_20261203/BRACCIO/ENDPOINT`. La copia viene riletta per dimensione e SHA-256 e la ricevuta viene scritta per ultima. Alla ripartenza si ricontrollano i file a 5.000 su WORK e SCRATCH, si rileggono O-A/O-B dall’archivio e si richiede `COMPLETED 0:0` per l’ID di quella fase. Conservare log SLURM, accounting, ricevute e SHA sul ramo dell’operatore. Riservare su WORK lo spazio per le sei copie e le metriche e verificare la quota reale prima del checkout.

**Rinfresco SCRATCH del 03/12.** Il registro locale consultato contiene il giro del 12/11 (job 64280872). Il successivo giro di manutenzione del progetto è quello del 03/12, già autorizzato nel piano ogni 21 giorni. «0- leggi le tabelline» controlla nel ledger e su Leonardo l’esito e la copertura di `data/processed/emg2pose_pose` e delle radici usate. Se il giro manca, lo coordina con l’operatore del rinfresco condiviso prima o durante i training, entro la scadenza del materiale di novembre. Il rinfresco di progetto ha un proprio ID. Per i risultati nuovi la conservazione oltre 40 giorni dipende dalle copie verificate su WORK.

**Se la continuazione si interrompe.** Conservare per quel job `.out`, `.err`, accounting, cartella di controllo, checkpoint parziale e motivi distinti del backward e del confine nelle ricevute disponibili. Se il termine SLURM precede la ricevuta, archiviare anche il segnale di scadenza quando presente. Un endpoint completo rimasto solo su SCRATCH va messo al sicuro con copia e verifica, mantenendo lo stato originale della fase. Il recupero scientifico proposto parte dal checkpoint verificato a 5.000 su WORK, in cartella nuova, con un nuovo ID e lo stesso preparatorio. L’operatore sottopone a Simone causa, stato dei dati, piano e preventivo prima di un nuovo invio. Rifare l’intera continuazione richiede fino a 32,67 GPU-ore e 261,33 ore locali oltre la spesa già sostenuta. I risultati parziali rimangono a disposizione della review.

## Ordine operativo dopo la review

1. **Revisore Claude.** Pubblica sul ramo `worktree-claude-training-engine` il file `docs/reviews/claude_review_contrastive_long_release_20261203.md`. Solo a verdetto favorevole include una volta il blocco emesso da `python3 scripts/release/contrastive_long_binding.py describe` sul commit esatto esaminato.
2. **Operatore Claude «0- leggi le tabelline».** Sul Mac, dal checkout pulito dello stesso commit, acquisisce il ramo del revisore. Esegue `python3 scripts/release/contrastive_long_binding.py bind-review "$REVIEW_SHA"`. Pubblica un commit figlio che aggiunge solo `results/infra/contrastive_targets_20261118/training_release_20261203/release_binding.json`. Verifica su origin lo SHA di deploy, esegue `python3 scripts/release/contrastive_long_binding.py check` e pubblica il medesimo SHA come riferimento di deploy su Leonardo. Il checkout congelato verifica la prova della review anche senza contattare origin.
3. **Preparazione.** Conferma saldo, quota, spazio, radici dati, presenza dei quattro input congelati, uscita e ID ancora liberi. Verifica la matrice con `python3 scripts/release/contrastive_long_jobs.py matrix`. Sul Mac il comando seguente prepara il checkout. L’operatore passa i soli campi `cmd` e `workdir` restituiti allo strumento di esecuzione e registra la ricevuta.

   ```bash
   python3 scripts/release/contrastive_long_jobs.py command checkout --sha "$DEPLOY"
   ```

4. **Tre fasi iniziali.** Verificato `COMPLETED 0:0` del checkout, SHA e percorso congelato, selezionare sul login la stessa venv e lo stesso ambiente del launcher. Per ciascuna cella eseguire il controllo di ingresso dal checkout congelato, raccogliere un estratto corrente dell’accounting del prerequisito e preparare il comando sul Mac. Un output del controllo deve attestare `release_valid=true` e `execution_started=false`. Gli argomenti fissano `TORCH_DIST_INIT_BARRIER=1`, walltime e risorse della cella. Esempio per C0, sostituendo il nome della cella per CN e CR:

   ```bash
   # Login Leonardo, dal checkout e con la venv WearUsFM attiva
   EXPECTED_SHA="$DEPLOY" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 scripts/release/contrastive_long_jobs.py run C0-5000 --validate-only
   # L'operatore salva sul Mac la riga corrente restituita da Leonardo
   sacct -X -n -P -j "$PARENT_JOB" -o JobIDRaw,JobName,State,ExitCode
   # Mac, dal commit di deploy
   python3 scripts/release/contrastive_long_jobs.py command C0-5000 --sha "$DEPLOY" --prerequisite-sacct "$SACCT_FILE"
   ```

5. **Tre continuazioni.** Per ciascun braccio attendere la propria fase a 5.000 completa, l’archivio e la rilettura O-A/O-B. Ripetere i due comandi della fase precedente con `C0-19618`, `CN-19618` o `CR-19618` e l’accounting del proprio job a 5.000. I bracci possono avanzare indipendentemente nei limiti del progetto. Ogni ID è monouso. Un invio ambiguo viene riconciliato dal ledger. L’operatore pubblica ricevute, accounting e consuntivo separando richiesta, effettivo e margine. A quel punto GPT legge i risultati.

Per riprodurre le verifiche locali vedere [comandi e selezione dei test](../results/infra/contrastive_targets_20261118/training_release_20261203/verification.md).
