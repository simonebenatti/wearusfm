# Linea 3 · Ripresa comune e preventivo dei training RMS100/fast125

**Consegna del 2 dicembre per la review di Claude.** La proposta confronta tre modelli a pari dose. C0 usa ancore e posa, CN aggiunge InfoNCE, CR aggiunge Rank-N-Contrast. Tutti usano il tokenizer T100-G, il modello 30M, lo stesso seme, batch globale 32, JEPA spento e quattro GPU con bf16, SDPA math e TF32 spento. Le ricette conservano i pesi calibrati λ InfoNCE = 0,11847082160202581 e λ Rank-N-Contrast = 0,32885281420266826. Il selettore del braccio determina quale termine entra nell’aggiornamento. [Piano e impronte delle sei ricette](../results/infra/contrastive_targets_20261118/training_proposal_20261202/plan.json)

### Che cosa succede al cambio di job

| Fase per ciascun braccio | Input e dose | Controllo |
|---|---|---|
| Iniziale | Inizializzazione comune, passi 1–5.000. Zero backward preparatori. | Il checkpoint e il riepilogo a 5.000 identificano il braccio, la ricetta e la politica di ripresa. |
| Continuazione | Il checkpoint a 5.000 è quello dello **stesso braccio**. Il primo batch reale è già preparato per l’aggiornamento 5.001. DDP esegue un backward preparatorio su quel batch, poi lo usa una sola volta per aggiornare i pesi. | Per ciascuno dei quattro rank, ricevuta della neutralità al confine e profilo numerico della fase. Il training aggiunge 14.618 aggiornamenti reali e termina a 19.618. |

Il passaggio preparatorio usa il reducer DDP vivo e una copia privata dello stato contrastivo già preparato. Il trainer scarta i gradienti del passaggio, ripristina i buffer e i generatori Python, NumPy e Torch. Verifica le impronte di studente, teacher, ottimizzatore, coda e copertura, stato temporaneo, batch, bersagli e RNG prima di effettuare l’aggiornamento. Uno scarto al confine o l’impossibilità di scrivere la ricevuta ferma la ripresa. Il profilo numerico della continuazione ha un nome distinto, così si conservano le ricevute di entrambe le allocazioni. [Implementazione](../src/wearusfm/training/ddp_resume.py) · [Ingresso di campagna](../scripts/contrastive_run.py)

### Che cosa coprono le evidenze

Su Leonardo il diagnostico CN ha localizzato la prima differenza nella riduzione al passo 545 e recuperato tutti i tensori scientifici del continuo al passo 576. È la prova su quattro A100 della tecnica al fork 544. Il controllo CPU distribuito del candidato confronta il codice di produzione nei tre bracci su un modello piccolo. La prima applicazione del nuovo codice su CUDA al confine 5.000 rimane da osservare. La ricevuta del 5.001 attesta la neutralità del passaggio preparatorio sullo stato e sul batch. Per asserire identità con un ipotetico training continuo fino a 19.618 servirebbe quel termine di confronto. [Diagnostico su Leonardo](reviews/contrastive_cn_restart_science_20261202.md) · [Test del percorso di produzione](../tests/cpu/test_contrastive_training_warmup.py)

**Verifica locale.** Sono passati 504 test distinti della selezione contrastiva, DDP e del lettore storico. Il test a quattro processi Gloo conta i backward effettivi nei tre bracci e confronta i checkpoint del primo e del secondo update dopo la ripresa con i rispettivi checkpoint del continuo. Anche le metriche confrontate, gli stati attivi dei generatori e i momenti di Adam coincidono. Nel controllo negativo una ricevuta già presente sul solo rank 2 arresta tutti i rank prima dell’update e il checkpoint conserva gli stessi byte. Il costruttore storico, eseguito dal sorgente congelato sui dati della calibrazione, ha ricostruito le stesse sei configurazioni del candidato. La verifica del vecchio pacchetto usa il checkout che Claude aveva rivisto e il relativo binding pubblicato. Il sorgente candidato viene rifiutato dal vecchio gate come previsto.

### Preventivo dei soli training

| Braccio | 1–5.000, GPU-ore stimate | 5.001–19.618, GPU-ore stimate | Totale stimato | Walltime richiesto per i due job | GPU-ore richieste |
|---|---:|---:|---:|---|---:|
| C0 | 7,35 | 21,49 | 28,84 | 2 h 55 + 8 h 10 | 44,33 |
| InfoNCE | 7,26 | 21,23 | 28,50 | 2 h 50 + 8 h 05 | 43,67 |
| Rank-N-Contrast | 7,12 | 20,81 | 27,92 | 2 h 50 + 7 h 55 | 43,00 |
| **Tre bracci** | **21,73** | **63,53** | **85,26** | **6 job GPU** | **131,00** |

Proiezione da 576 passi osservati per braccio. Per ogni fase il tetto storico usa 1,5 volte la proiezione più 300 secondi, arrotondato ai 5 minuti superiori. Il costo isolato del backward aggiuntivo al 5.001 è da misurare e ricade nel margine di fase. Con un checkout comune il tetto proposto è **131 GPU-ore e 1.048,27 core-ore**. Applicando il margine contabile SLURM storico di sei minuti per ciascuna delle sette allocazioni, l’inviluppo è **133,40 GPU-ore e 1.067,87 core-ore**. Le valutazioni downstream richiedono un preventivo separato. Il residuo di 12,84 GPU-ore sul preflight appartiene alla fase diagnostica. [Preventivo riproducibile](../results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json)

### Dal verdetto tecnico al confronto scientifico

La review richiesta riguarda il codice di ripresa, le sei ricette, il preventivo e questa proposta di accettazione. Il rapporto storico resta `FAILED_REQUIRES_REVIEW` per quattro primi momenti di Adam nel CN ordinario. La proposta è riconoscere quel singolo rilievo come spiegato dal diagnostico `SUPPORTED`, mantenendo le altre verifiche e le soglie originarie. Il piano candidato ha `training_approved=false`.

Per una release eseguibile occorrono il verdetto di Claude su questo diff, la decisione di spesa di Simone e un vincolo verificabile fra il nuovo sorgente e le ricevute storiche ammesse. Il validatore attuale respinge sia il rapporto storico fallito come nullaosta sia una coorte con sorgente diverso. Il futuro adattamento deve autenticare la coppia dei rapporti storici esatti, lo stesso fork e il diff di esecuzione rivisto, con pin del budget e della decisione. Deve rifiutare un ulteriore fallimento, un rapporto diverso, un altro sorgente o un’altra coorte. Il checkout e i lanci competono alla chat Claude «0- leggi le tabelline» dopo la release. I due file della prima fase vanno archiviati con SHA prima che la continuazione aggiorni `checkpoint.pt` e `summary.json`.

A 5.000 si legge la posa del teacher a titolo descrittivo. A 19.618 si valutano posa dinamica, P1 ed EPN612, con UCI e P2 descrittivi. Si mantengono le tre coppie CN–C0, CR–C0 e CN–CR e la regola statistica registrata. Le metriche intermedie servono a interpretare il confronto a dose pari. [Piano di valutazione originario](../results/infra/contrastive_targets_20261118/plan.json)
