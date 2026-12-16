# Linea 3 · Posa a 19.618 · 16/12/2026

[Protocollo](../../../../../docs/contrastive_eval19618_20261216.md) · [autorizzazione e precedenza](https://github.com/simonebenatti/wearusfm/commit/bb3962342360f862400db7f52cce3a729455c8fc) · [deploy verificato](https://github.com/simonebenatti/wearusfm/commit/be9aef3169bc55926a33b9ab3bd73696f92c4ad4).

## Lettura parziale alle 19:15 CET

**Due ridge verificate su tre. Nessun verdetto di coorte.** I teacher sono congelati prima del proiettore. Il lettore lineare usa la media dei 64 latenti a ogni passo. Per C0 e CR, la scelta della regolarizzazione sui 40 utenti di training si è chiusa a α = 100.000 senza ambiguità al bordo. Stessi 15 utenti di validazione, 8.327 finestre dinamiche utilizzabili e 20.119.920 valori validi.

| Modello | E_dyn ↓ | Correlazione centrata ↑ | Varianza predetta / reale | MAE, rad ↓ |
|---|---:|---:|---:|---:|
| [C0 · controllo](analysis/C0-ridge/report.json) | 0,842550 | 0,397159 | 17,15% | 0,300356 |
| [CR · Rank-N-Contrast](analysis/CR-ridge/report.json) | 0,840707 | 0,399119 | 15,80% | 0,300910 |
| CN · InfoNCE | in sospeso | — | — | — |
| T100-G storico | 0,838933 | 0,401443 | 16,88% | 0,300068 |

Il rapporto E_dyn misura l’errore dopo aver tolto il livello medio per finestra e giunto, diviso per la variabilità reale. La differenza puntuale fra CR e C0 è piccola, 100 × (1 − 0,840707 / 0,842550) ≈ 0,22% di riduzione dell’errore. La soglia prespecificata per un beneficio utile è il 2%. Con CR la correlazione cresce di 0,002, ma la variabilità predetta diminuisce e l’errore assoluto cresce leggermente. Rimane il problema di movimenti predetti troppo poco ampi. C0 ha un E_dyn superiore dello 0,43% al riferimento storico. Cambiano anche le finestre dei bersagli fisici e l’infrastruttura.

Solo osservazioni descrittive sulle celle completate, con un seme e dati di sviluppo. Nessun test formale a due, nessuna imputazione di CN, nessun intervallo del confronto registrato o decisione di equivalenza. [Statistiche controllate](partial.json). I parametri del confronto a tre e l’ordine delle valutazioni restano invariati.

### Esito operativo

| Job | Stato SLURM | Durata | Esito |
|---|---|---:|---|
| 109844 / 110028 | COMPLETED 0:0 | 44 / 81 s | Checkout e G-1 validi |
| 110271 / 110549 | COMPLETED 0:0 | 3.640 / 74 s | C0 estrazione e ridge PASSED |
| 110257 / 110319 | COMPLETED 0:0 | 3.567 / 80 s | CR estrazione e ridge PASSED |
| 110247 | TIMEOUT | 3.807 s | CN senza ricevuta di fine estrazione |
| 110307 / 110586 | CANCELLED | 0 / 0 s | Ridge CN e rapporto mai iniziati |

Il 16/12 alle 19:12:23 CET, SLURM ha fermato CN per tempo esaurito. TIMEOUT prevale sul campo ExitCode 0:0. Richiesta identica di 3.600 s alle tre GPU, nessuna estensione. Il cluster dichiara OverTimeLimit di 3 min e KillWait di 180 s. Il tempo effettivo è di **3,0594 GPU-ore e 24,9117 core-ore** inclusa la fase interrotta. Si superano di 0,0594 GPU-ore le 3 richieste, entro l’inviluppo contabile di 3,30 GPU-ore e 49,5333 core-ore. Non è un credito per nuovi job.

Il test sui tempi di inferenza aveva stimato necessari rispettivamente 2.515, 2.516 e 2.521 s per C0, CN e CR, a partire da 1.845 s storici. I rapporti di velocità del solo passaggio nel modello erano circa 1. Il tempo complessivo si è quasi raddoppiato anche per i due job riusciti. Il benchmark del solo modello ha sottostimato il costo totale. I dati non isolano la causa fra lettura, preparazione, inferenza sull’intero campione, scrittura e validazione.

### Stato dei file CN

Sotto `$SCRATCH/wearusfm_runs/results/contrastive-eval19618-20261216/CN-pose` rimangono i due NPZ. [Entrambi superano il CRC](CN-pose/integrity-CN.txt). La provenienza del train, registrata alle 19:12:12, identifica il checkpoint CN di G-1 e il file train verificato. Il file di validazione è stato scritto entro le 19:11:59. L’ordine nel [codice congelato](https://github.com/simonebenatti/wearusfm/blob/be9aef3169bc55926a33b9ab3bd73696f92c4ad4/scripts/release/eval19618_extract.py#L346-L379) colloca l’arresto dopo il controllo a posteriori dei sorgenti e dello stato congelato, e prima della certificazione finale della validazione. Non conosciamo l’istruzione esatta.

[Struttura verificata](CN-pose/val_structure.json) in sola lettura. Le rappresentazioni hanno dimensioni 18.548 × 160 × 384. Le intestazioni dei latenti e delle predizioni coincidono. A parità di split coincidono i digest dei payload di target, mask, meta_json, std, pose_var, dim, n_recordings e has_head. Le configurazioni concordano a meno del percorso del rispettivo checkpoint. Mancano la verifica completa dei valori dei latenti e delle predizioni di CN, la provenienza di val, la ricevuta e il PASSED. Non si può trasformare un timeout in successo retroattivo.

[Impronte dei prodotti certificati](products.json) calcolate su Leonardo e confrontate con le rispettive ricevute, incluse cache e predizioni. [Controllo riproducibile](verify_partial.py) dal checkout di deploy con PYTHONPATH=src:scripts, passando il percorso assoluto di questa cartella. Verifica gli hash, le dipendenze, i dati di supporto, la selezione ridge e ricostruisce E_dyn dalle somme per utente e da correlazione e rapporto di varianza.

## Invii e dipendenze

Checkout 109844 e G-1 110028 conclusi alle 17:58:19 e 18:04:28 CET, entrambi COMPLETED 0:0. L'[esito G-1](analysis/g1/g1.json) conferma tutte le sei fasi di training e le impronte delle copie su WORK. Il file [copies.sha256](copies.sha256) riporta i digest delle corrispondenti ricevute SCRATCH confrontate byte per byte con WORK. Si valutano esclusivamente i tre checkpoint a 19.618. I job sono sullo stesso deploy, con GPT operatore per la sola posa.

| Braccio | Estrazione GPU | Ridge dopo estrazione |
|---|---:|---:|
| C0 · controllo | 110271 | 110549 |
| CN · InfoNCE | 110247 | 110307 |
| CR · Rank-N-Contrast | 110257 | 110319 |

Partenza delle tre GPU alle 18:08:56. Rapporto 110586 vincolato al successo di tutte le ridge. Gli ID sono chiusi a nuovi invii. Richieste complessive di 3 GPU-ore e 43,9333 core-ore, margine contabile 0,30 e 5,60. I job di classificazione, le continuazioni a 49.046 e le attività di storage sono esterni. La coda dell'utente va controllata per intero per gli scambi.

[Contabilità](accounting.json) e [sacct](accounting.psv) hanno gli stessi ID del registro. I campi del file grezzo sono JobIDRaw, JobName, State, ExitCode, ElapsedRaw, AllocCPUS, AllocTRES, Submit, Start, End, TimelimitRaw, Partition. Il consuntivo include il tempo di CN fino al timeout e zero secondi per i due job mai iniziati. I file in ledger riportano i campi di invio, non lo stato finale del calcolo. Gli SHA dei log riguardano i byte originali prima della compressione.

## Due conferme tardive di SLURM

Per [C0](incident_110271) e [rapporto](incident_110586) il client sbatch è uscito con codice 1 dopo circa 60 secondi e messaggio “Socket timed out on send/recv operation”. Il submitter 814da4bc ha interpretato inizialmente la risposta come rifiuto. Le letture di squeue, sacct e scontrol identificano un solo job per nome e commento. Per il rapporto, la prima ricerca per nome era vuota e la ricerca contabile diretta per ID ha ritrovato il job. L'accounting riporta l'accettazione rispettivamente 5 e 20 secondi dopo il messaggio di errore sul Mac.

Rettifica limitata a ciascuno dei due stati iniziali, sotto lock, previa prova su copia e vincolo SHA sullo stato e sulle evidenze. Registrato il passaggio ad ambiguo, poi usato il submitter originale con `--riconcilia`. La storia comprende il codice di uscita locale del primo e unico tentativo. Nessuna risottomissione né modifica del submitter, del checkout o delle dipendenze. Sono conservati i due stati, le verifiche di Leonardo e il codice puntuale della rettifica compresso come prova. In una successiva revisione del submitter conviene classificare fin dall'inizio il timeout del socket come ambiguo.
