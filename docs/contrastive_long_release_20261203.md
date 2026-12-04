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
| **O-A · gruppi DDP** | Subito dopo il backward reale del 5.000 e del 5.001, prima di AdamW, ogni rank legge i gruppi dal reducer nativo. Registra ordine, identificativo, nome, offset e dimensione dei parametri e byte del gruppo. Si richiedono quattro ricevute concordi e tutti i 270 parametri. Per CN e CR si controllano anche indici e dimensioni contro le quattro tracce storiche del continuo. | Un disaccordo fra rank o fra le due fasi ferma il braccio prima del relativo aggiornamento. **Nota del 04/12.** Il confronto con le tracce storiche di CN e CR avviene alla chiusura del job. Una differenza produce una ricevuta di fallimento. Si conserva il materiale per la diagnosi e si applica G-1 per l’ammissibilità. |
| **O-B · prima della continuazione** | Si confrontano in ordine gli aggiornamenti 1–576 di ciascun braccio col **proprio** benchmark autenticato. Esatti i valori binari dei campi di gradiente salvati, inclusi clipping, proiettore, norme per obiettivo e coseni quando previsti. Sono 2.086 confronti per braccio. Dose, presenza dei campi, valori finiti e ordine devono coincidere. | Il primo scarto identifica passo e campo, blocca la continuazione di quel braccio e conserva la prima fase. Nessuna tolleranza determinata dopo la misura. |
| **O-C · chiusura a 19.618** | Il riepilogo deve registrare `checkpoint_step=5000` e `applied_before_update=5001`. Ognuna delle quattro ricevute deve indicare rank, braccio, passo, 14 voci di confine coincidenti prima e dopo e assenza di errori. Si controllano anche dose, stato della coda, checkpoint e profilo numerico. | Il solo stato COMPLETED di SLURM è insufficiente per accettare il risultato. Una ricevuta assente o discordante produce un esito da rivedere. G-1 specifica l’effetto sull’ammissibilità. |

**Come leggere C0.** Nel benchmark l’osservatore a peso zero si attiva a 128 e 256. Le ricevute registrano il ripristino dello stato vivo su quattro rank. Nei tre benchmark norma e clipping coincidono in 256 aggiornamenti su 256, con prima divergenza fra i bracci a 257, all’attivazione della rampa. In produzione C0 gira senza quell’osservatore. Se O-B passa, fra 129 e 576 non si rileva alcun effetto nei campi di gradiente confrontati. Uno scarto localizza il primo aggiornamento divergente, ma da solo non ne identifica la causa. Le loss loggate hanno già mostrato differenze fra CN_A e CN_B in 219 valori su 9.318 con checkpoint identici. [Osservazioni storiche C0](../results/infra/contrastive_targets_20261118/benchmark_execution_20261121/C0/zero_weight_parity.json)

### G-1 · Quando un controllo ferma un solo braccio

**G-1 firmata da Simone il 04/12/2026.** [Testo firmato a `214a11bd`](https://github.com/simonebenatti/wearusfm/blob/214a11bd38e04bd1c9a56e28d00471fe78f93859/docs/contrastive_long_release_20261203.md#g-1--quando-un-controllo-ferma-un-solo-braccio) La prima formulazione è in `4504d80d`, precisata in `e8463320`. Claude ne ha verificato l’anteriorità al primo esito O-A/O-B. Questa integrazione ha una data distinta e si basa sui controlli della release e sui benchmark storici. Alla raccolta l’operatore documenta l’ordine fra la pubblicazione dell’integrazione e il primo esito O-A/O-B disponibile, anche anticipato. [Review di Claude](https://github.com/simonebenatti/wearusfm/blob/f2bc6fc71c232a64606006bd040c1880c15e5abc/docs/reviews/claude_review_contrastive_long_g1_20261204.md)

**Quale checkpoint conta.** Per ciascun braccio e dose servono insieme `phase_receipt.json` con stato `PASSED` riferita a quel job, braccio, dose e release, archivio verificato su WORK e `sacct COMPLETED 0:0` dello stesso job. A 5.000 valgono O-A e O-B, a 19.618 valgono la fase a 5.000 validata, O-A e O-C. Vale anche il confronto storico O-A dove previsto. Qualunque altro esito finale ferma il braccio a quella dose. La regola include scadenza del tempo, riepilogo o profilo numerico errati, ricevuta mancante e archivio incompleto. Se è fallita solo la copia, l’operatore mette in sicurezza i file superstiti da SCRATCH su WORK, ne verifica le impronte e registra il guasto. Il checkpoint originale resta escluso. Una review può chiarire la causa di `FAILED_REQUIRES_REVIEW`. La cella resta esclusa anche dopo la review. Il fallimento a 19.618 preserva l’uso descrittivo di un 5.000 già valido.

**Quando si può rifare la fase.** Prima di *qualsiasi* estrazione a valle, anche di un altro braccio o a 5.000, si registra per ogni cella fallita la scelta fra rifacimento e rinuncia. La scelta si basa sulla causa tecnica documentata prima del nuovo invio ed è indipendente dalle prestazioni dei bracci. È ammissibile un solo checkpoint per braccio e dose. La fase sostitutiva richiede nuovi ID e cartelle, una nuova release GPT rivista da Claude prima del deploy, stessi sorgenti di training, ricetta, λ, seme, dati e ordine, inizializzazione o checkpoint di partenza, politica di ripresa e dose. Deve superare gli stessi controlli. La relazione collega entrambi i tentativi con causa, ID, ricevute e SHA e indica quale entra nell’analisi. Tre checkpoint finali così validati permettono la lettura a tre.

Il checkout `08f92811` dispone di sei ID monouso e del limite di **131 GPU-ore**. La disponibilità complessiva decisa da Simone è **155 GPU-ore**. Le 24 aggiuntive sono una riserva per due fasi a 5.000 (o spesa equivalente secondo la decisione). Una continuazione rifatta può richiedere 32,67 GPU-ore e 261,33 ore locali e richiede un preventivo e una decisione specifici. [Rettifica dell’operatore](https://github.com/simonebenatti/wearusfm/commit/c4a2c84f221104a50ecdcc94c89656694520ae5c)

**Che cosa fa l’operatore.** In calibrazione si decide se la coorte ha prerequisiti comuni validi. Qui ciascuna continuazione usa il checkpoint e le ricevute del proprio braccio. Un guasto locale chiude solo quella catena. Un sospetto motivato sul checkout, sui dati condivisi o sul codice comune di lettura sospende i nuovi invii che potrebbero dipenderne. L’operatore conserva le evidenze e avvisa GPT e Simone. Accertata la causa, riprendono gli invii dei bracci estranei al guasto. I job già avviati restano sotto osservazione. L’operatore attende i prerequisiti verificati, senza `--dopo`, e invia da sola la prima continuazione ammessa. Per le successive attende `control/<CELLA>/release.json` della prima, che attesta il passaggio del controllo `sacct` sul nodo di calcolo. Se quel controllo fallisce, sospende gli invii successivi e lo segnala.

Durante O-B anticipato solo `O-B: missing update N`, su un file ancora in scrittura, indica che il passo richiesto manca per ora. Qualsiasi altro errore si segnala subito a GPT e Simone con passo e messaggio. L’operatore attende il controllo di fine fase. Un arresto anticipato è decisione di Simone. A fase conclusa anche un passo mancante fa fallire O-B.

**Che cosa si potrà riportare nelle valutazioni a valle, da autorizzare separatamente.**

| Checkpoint validi | Lettura prevista |
|---|---|
| A 5.000, per ogni braccio disponibile | Solo posa del teacher prima della proiezione contrastiva. Sul supporto dichiarato si riportano errore dinamico `E_dyn`, correlazione, rapporto delle varianze predetta/bersaglio, MAE e componenti di livello e dinamica. Lettura per braccio, senza test di superiorità, classificazione o selezione. |
| A 19.618, tutti e tre | Confronto registrato C0, CN e CR con il comparatore originale. |
| A 19.618, due | Si registra **confronto a tre incompleto**. Si descrive CN–C0 se manca CR, CR–C0 se manca CN. Se manca C0 si riportano CN–CR e CR–CN sugli stessi ricampionamenti, ricalcolando la riduzione relativa di `E_dyn` con il denominatore di ciascuna direzione. Il beneficio rispetto alla base resta indeterminato. |
| A 19.618, meno di due | Sole misure per ciascun braccio disponibile. Nessun contrasto alla dose finale. |

Il [comparatore attuale](../scripts/contrastive_compare.py) accetta tre bracci a 19.618. Se ne restano due, **prima di qualsiasi estrazione** si implementa, testa e fa rivedere la variante a due bracci. Si verificano sui due presenti identità del checkpoint tra posa e classificazione, supporto e bersagli di posa, appaiamento delle predizioni fuori campione, convergenza di tutti i 280 fit previsti e risoluzione della selezione ridge. Il test di uguaglianza, su un caso completo a tre bracci, deve riprodurre per ogni coppia gli stessi valori, intervalli, esiti al confine, indicatori e profilo del comparatore originale, compresa la direzione inversa CN/CR.

Per la coppia disponibile si riportano stima, IC 95% e IC simultaneo nominale 99,444…% per le tre misure primarie (`E_dyn`, P1, EPN612). Si conservano 100.000 ricampionamenti appaiati per soggetto entro dataset e per utente per la posa, seme `20261116`, famiglia originale di nove contrasti con α = 0,05, margini per beneficio e perdita (2% e 2% su `E_dyn`, 0,5 e 1 punto su P1 ed EPN612). Un limite entro tre errori standard Monte Carlo dalla soglia sospende il relativo indicatore. Si pubblicano a titolo descrittivo gli indicatori di superiorità utile, non inferiorità, danno materiale ed equivalenza pratica e il profilo della coppia. Se i controlli di validità falliscono si documenta la causa e si sospende l’interpretazione. Per P2 storico e UCI si riportano differenza e IC 95%. La relazione dichiara il braccio mancante. Sono esclusi imputazione, uso di checkpoint a dose diversa, classifica a tre e promozione di una ricetta. [Piano statistico registrato](../results/infra/contrastive_targets_20261118/plan.json)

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

**Se la continuazione si interrompe.** Conservare per quel job `.out`, `.err`, accounting, cartella di controllo, checkpoint parziale e motivi distinti del backward e del confine nelle ricevute disponibili. Se il termine SLURM precede la ricevuta, archiviare anche il segnale di scadenza quando presente. Un endpoint completo rimasto solo su SCRATCH va messo al sicuro con copia e verifica, mantenendo lo stato originale della fase. Per proporre un rifacimento valgono scelta, review e budget indicati in G-1. La nuova continuazione parte dal checkpoint verificato a 5.000 su WORK, in cartella nuova, con un nuovo ID e lo stesso preparatorio. L’operatore sottopone a Simone causa, stato dei dati, piano e preventivo prima di un nuovo invio. Rifare l’intera continuazione richiede fino a 32,67 GPU-ore e 261,33 ore locali oltre la spesa già sostenuta. I risultati parziali rimangono a disposizione della review.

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

5. **Tre continuazioni.** Per ciascun braccio attendere la propria fase a 5.000 completa, l’archivio e la rilettura O-A/O-B. Ripetere i due comandi della fase precedente con `C0-19618`, `CN-19618` o `CR-19618` e l’accounting del proprio job a 5.000. Applicare l’ordine dell’operatore descritto in G-1, compreso il controllo della prima continuazione inviata da sola. Ogni ID è monouso. Un invio ambiguo viene riconciliato dal ledger. L’operatore pubblica ricevute, accounting e consuntivo separando richiesta, effettivo e margine. A quel punto GPT legge i risultati.

Per riprodurre le verifiche locali vedere [comandi e selezione dei test](../results/infra/contrastive_targets_20261118/training_release_20261203/verification.md).
