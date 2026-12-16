# Linea 3 · Posa a 19.618 · 16/12/2026

[Protocollo](../../../../../docs/contrastive_eval19618_20261216.md) · [autorizzazione e precedenza](https://github.com/simonebenatti/wearusfm/commit/bb3962342360f862400db7f52cce3a729455c8fc) · [deploy verificato](https://github.com/simonebenatti/wearusfm/commit/be9aef3169bc55926a33b9ab3bd73696f92c4ad4).

## Invii e dipendenze

Checkout 109844 e G-1 110028 conclusi alle 17:58:19 e 18:04:28 CET, entrambi COMPLETED 0:0. L'[esito G-1](analysis/g1/g1.json) conferma tutte le sei fasi di training e le impronte delle copie su WORK. Il file [copies.sha256](copies.sha256) riporta i digest delle corrispondenti ricevute SCRATCH confrontate byte per byte con WORK. Si valutano esclusivamente i tre checkpoint a 19.618. I job sono sullo stesso deploy, con GPT operatore per la sola posa.

| Braccio | Estrazione GPU | Ridge dopo estrazione |
|---|---:|---:|
| C0 · controllo | 110271 | 110549 |
| CN · InfoNCE | 110247 | 110307 |
| CR · Rank-N-Contrast | 110257 | 110319 |

Partenza delle tre GPU alle 18:08:56. Rapporto 110586 vincolato al successo di tutte le ridge. Gli ID sono chiusi a nuovi invii. Richieste complessive di 3 GPU-ore e 43,9333 core-ore, margine contabile 0,30 e 5,60. I job di classificazione, le continuazioni a 49.046 e le attività di storage sono esterni. La coda dell'utente va controllata per intero per gli scambi.

[Contabilità](accounting.json) e [sacct](accounting.psv) hanno gli stessi ID del registro. I campi del file grezzo sono JobIDRaw, JobName, State, ExitCode, ElapsedRaw, AllocCPUS, AllocTRES, Submit, Start, End, TimelimitRaw, Partition. Il consuntivo somma solo le allocazioni completate. I file in ledger riportano i campi di invio, non lo stato finale del calcolo. Gli SHA dei log riguardano i byte originali prima della compressione.

## Due conferme tardive di SLURM

Per [C0](incident_110271) e [rapporto](incident_110586) il client sbatch è uscito con codice 1 dopo circa 60 secondi e messaggio “Socket timed out on send/recv operation”. Il submitter 814da4bc ha interpretato inizialmente la risposta come rifiuto. Le letture di squeue, sacct e scontrol identificano un solo job per nome e commento. Per il rapporto, la prima ricerca per nome era vuota e la ricerca contabile diretta per ID ha ritrovato il job. L'accounting riporta l'accettazione rispettivamente 5 e 20 secondi dopo il messaggio di errore sul Mac.

Rettifica limitata a ciascuno dei due stati iniziali, sotto lock, previa prova su copia e vincolo SHA sullo stato e sulle evidenze. Registrato il passaggio ad ambiguo, poi usato il submitter originale con `--riconcilia`. La storia comprende il codice di uscita locale del primo e unico tentativo. Nessuna risottomissione né modifica del submitter, del checkout o delle dipendenze. Sono conservati i due stati, le verifiche di Leonardo e il codice puntuale della rettifica compresso come prova. In una successiva revisione del submitter conviene classificare fin dall'inizio il timeout del socket come ambiguo.
