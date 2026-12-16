# Linea 3 · Da 19.618 a 49.046 aggiornamenti

**16 dicembre 2026 · Piano e preventivo incrementale.** Simone ha scelto «portiamo tutti e 3 i bracci a 49k». La scelta riguarda C0, CN e CR, indipendentemente dai punteggi. Questa prima pubblicazione fissa disegno e stima. Il pacchetto eseguibile avrà un commit distinto, con test e consegna per la review. Claude «0- leggi le tabelline» gestisce gli invii, i controlli su Leonardo e la raccolta.

## Che cosa misura l’estensione

Si porta a termine il calendario WSD già impostato su **49.046** aggiornamenti. A 19.618 la domanda resta quella registrata nella [regola G-1 firmata](https://github.com/simonebenatti/wearusfm/blob/214a11bd38e04bd1c9a56e28d00471fe78f93859/docs/contrastive_long_release_20261203.md#g-1--quando-un-controllo-ferma-un-solo-braccio). Si conservano i tre checkpoint e i criteri originali. I risultati a 49.046 permetteranno di verificare se i benefici relativi delle due loss cambiano con l’esposizione e con la discesa del learning rate. Il punto a 39.237 separa il tratto stabile dal decay. Le valutazioni delle rappresentazioni, compresa l’eventuale lettura a 39.237, richiedono piano statistico e preventivo separati prima delle estrazioni. Un solo seme per braccio limita l’inferenza sulla variabilità fra training.

Si parte da ogni **checkpoint valido dello stesso braccio**. Il disegno conserva 30M T100-G, RMS100/fast125, posa e ancore, JEPA spento, seme 0, batch globale 32, AdamW, quattro rank, bf16 math e TF32 disattivato. C0 è il controllo, CN aggiunge InfoNCE e CR Rank-N-Contrast con i rispettivi λ calibrati. La ricetta cambia solo in `max_steps`. Identici dati, ordine, maschere, inizializzazione di riferimento, profilo, warmup di 1.962 già consumato, LR di picco 10⁻⁴, `total_steps=49046`, `decay_fraction=0.2`. Dopo **39.237 aggiornamenti completati** rimangono 9.809 aggiornamenti del decay. Il primo usa ancora il picco nella convenzione a indice zero del trainer. [Ricette e confronto originali](contrastive_long_release_20261203.md) · [Implementazione WSD di partenza](https://github.com/simonebenatti/wearusfm/blob/08f9281177517a81c6564e59b2cdb7667507ebe6/src/wearusfm/training/run.py#L879)

## Prove di partenza al 16/12

Ho confrontato il [registro dell’operatore](https://github.com/simonebenatti/wearusfm/commit/bbe7618fada35a31188db9c38ca145b18de49315) con accounting, coda e ricevute su WORK. Ho verificato le quattro copie delle ricevute contro gli SHA-256 remoti e ricalcolato anche quelli di checkpoint, riepilogo, config e release di C0 a 19.618. [Ricevute archiviate](../results/infra/contrastive_targets_20261118/extension_49046_20261216/parents/)

| Braccio | 5.000, PASSED e COMPLETED 0:0 | 19.618 | Disponibilità |
|---|---|---|---|
| C0 | 66101775 · 5.349 s | 67014911 · 15.149 s | PASSED, COMPLETED 0:0, checkpoint `19d8ed21…cd58` |
| CN | 66101777 · 5.277 s | 21714 | PENDING per priorità al controllo, impronte da acquisire |
| CR | 66101801 · 5.289 s | 21716 | PENDING per priorità al controllo, impronte da acquisire |

Il checkout storico `08f92811` (66101553, 21 s) e i quattro training completati costano finora **34,5156 GPU-ore e 276,1478 ore locali**. Le due allocazioni storiche pendenti impegnano fino ad altre 64 GPU-ore e 512 ore locali. A chiusura Claude aggiorna il consuntivo effettivo della campagna precedente, separato da questa estensione. Il limite operativo di 131 e la disponibilità di 155 GPU-ore della campagna precedente riguardano il perimetro del 03–04/12. [Decisione e rettifica](https://github.com/simonebenatti/wearusfm/commit/c4a2c84f221104a50ecdcc94c89656694520ae5c)

## Preventivo aggiuntivo

Due job per braccio. La prima fase aggiunge 19.619 aggiornamenti e archivia il pre-decay. La seconda riprende quel checkpoint e ne aggiunge 9.809. Ogni job richiede un nodo, 4 GPU, 32 CPU e 240 GiB, partizione `boost_usr_prod`, QoS `normal`. Ogni durata è inferiore alle 24 ore della partizione. Il checkout comune su `lrd_all_serial` usa 4 CPU, 2 GiB e 4 minuti.

| Braccio | Secondi/update osservati / benchmark | 39.237 attese, GPU-h | Limite job | 49.046 attese, GPU-h | Limite job | Totale richiesto, GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 1,0363 / 1,3230 | 22,59 | 10 h 55 | 11,29 | 5 h 30 | 65,67 |
| CN | 1,0554 / 1,3074 | 23,01 | 10 h 50 | 11,50 | 5 h 30 | 65,33 |
| CR | 1,0578 / 1,2810 | 23,06 | 10 h 35 | 11,53 | 5 h 20 | 63,67 |

| Perimetro incrementale | GPU-ore | Ore locali |
|---|---:|---:|
| Stima sui tempi di produzione dei sei training | 102,9825 | 823,8598 |
| Sensibilità sui soli benchmark a 576 | 127,8928 | 1.023,1424 |
| **Tetto proposto delle richieste, con checkout** | **194,6667** | **1.557,60** |
| Margine contabile per sette allocazioni | 2,40 | 19,60 |
| **Inviluppo di pianificazione** | **197,0667** | **1.577,20** |

Per C0 ho diviso la durata SLURM della continuazione per 14.618. Per CN e CR uso la rispettiva fase a 5.000 divisa per 5.000. Le due ultime stime includono l’avvio e sono provvisorie. Alla raccolta si confrontano con la velocità realmente osservata nelle due continuazioni. Per il limite uso il maggiore fra il tempo osservato e il [benchmark del braccio](../results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json), moltiplico per gli aggiornamenti aggiuntivi e per 1,5, aggiungo 300 s e arrotondo per eccesso a 5 minuti. Il trainer ha 300 s in meno del limite del job. Per l’inviluppo si sommano separatamente OverTimeLimit 180 s e KillWait 180 s per allocazione, verificati il 16/12. Le attese in coda, rifacimenti e valutazioni sono fuori stima. Il limite totale è calcolato sui secondi interi. [Codice riproducibile](../results/infra/contrastive_targets_20261118/extension_49046_20261216/estimate.py) · [Conti per fase](../results/infra/contrastive_targets_20261118/extension_49046_20261216/estimate.json)

## Vincoli prima del primo invio

1. **Chiudere le due continuazioni storiche con il loro operatore.** Per ciascun genitore richiedere identificativo previsto, `COMPLETED 0:0`, `phase_receipt.json` PASSED, archivio integro e corrispondenza delle impronte, compresi O-A/O-B a 5.000 e O-A/O-C a 19.618. Acquisire le impronte di CN e CR dalle vere ricevute. Una fase invalida si tratta secondo G-1 prima di fissare la matrice eseguibile. Il merito predittivo di un braccio resta estraneo alla scelta.
2. **Riservare la finestra storage.** Claude attende la coda di Simone vuota per gli scambi, senza eccezione per prefissi. Prima del gruppo 2 scrive nel registro la finestra concordata con la linea 3. Lasciare la coda libera anche dal nuovo checkout fino alla chiusura dei due scambi e al controllo finale delle nove cartelle. Verificare nuovamente percorsi e impronte dopo gli scambi. [Decisione storage](https://github.com/simonebenatti/wearusfm/commit/59a79daf01fc08456fa5f005982962ddbfdb8db6)
3. **Input prima del 22/12.** Il 16/12 coincidono i quattro SHA di manifest, scale, durate e statistiche di posa. I nove scambi non attestano la durata delle registrazioni di training su SCRATCH. Prima della scadenza possibile dal 22/12 occorre che l’operatore confermi la conservazione per l’intera finestra coda + esecuzione dei dati delle due radici, incluse le registrazioni EMG e `emg2pose_pose`. Verificare manifest e copertura dei file reali prima di ogni fase. In assenza di garanzia sospendere gli invii e coordinare la conservazione con chi gestisce lo storage. Nessuna modifica ai dati rientra in questa campagna.
4. **Spazio e saldo.** Il 16/12 WORK, progetto Lustre 20147512, riporta 936.249.272 KiB su 1.073.741.824, circa 131,1 GiB disponibili. SCRATCH riporta 5,7 PiB liberi condivisi e quota utente senza limite numerico. Con ca. 463 MB per checkpoint e 295 MB di log a 19.618, sei archivi con log cumulativi e due copie di stato per fase stanno intorno a 10 GB. Riservare prudenzialmente almeno 15 GiB netti su WORK e 20 GiB su SCRATCH per l’intera estensione, oltre alle scritture concorrenti. `saldo -b` mostra 637.973 ore locali residue e 155.745 mensili prima degli impegni, con possibile sottostima dei consumi già segnalata nel piano storage. Rileggere quota, saldo, impegni delle altre linee, reservation, manutenzione e disponibilità prima di inviare.
5. **Release dedicata.** Si ereditano dal deploy `08f92811` le evidenze, la ricetta e la politica di ripresa. Nuovi digest, passaggio di provenienza, scadenze, ricevute, percorsi, ID, preventivo e legame fra review e codice richiedono verifica sul pacchetto nuovo. Si registra la decisione sul tetto incrementale e si acquisisce la review favorevole di Claude prima del deploy. Il solo operatore usa il submitter e il ledger comuni, con checkout congelato verificato, un tentativo per ID e senza `--dopo`.

## Riprese, controlli e arresti

Ogni fase usa una cartella esclusiva su SCRATCH alimentata dall’archivio WORK autenticato del proprio genitore. Il primo passo reale sarà rispettivamente 19.619 o 39.238. Ripristinare studente, teacher EMA, AdamW inclusi momenti e contatori, stato del monitor, RNG CPU e GPU dei quattro rank, passo del flusso dati e stato contrastivo inclusi coda, contatori e copertura. Verificare l’identità della configurazione, del checkpoint, dei dati e della provenienza. Applicare una sola volta `neutral_backward_v1` al primo batch disponibile. Servono quattro ricevute di neutralità, nessun avanzamento prima del vero update e lo stesso profilo numerico.

Il vecchio codice ha rilevato i gruppi DDP a 5.000 e 5.001. Il primo confronto disponibile è quindi 5.001 contro 19.619, senza misura diretta a 19.618. Registrare ordine e composizione dei gruppi sui quattro rank per tutti i 270 parametri a 19.619, 39.237, 39.238 e 49.046. A 39.237→39.238 il confronto è diretto. Controllare prefisso delle metriche, passi aggiunti, learning rate, gradienti, clipping, pesi contrastivi, dose ed esito del trainer. Conservare checkpoint di ripresa e copia WSD nominata, config, riepilogo, profili, log e ricevute. Rileggere per dimensione e SHA su WORK. Per accettare servono ricevuta PASSED e accounting COMPLETED 0:0 dello stesso job.

Inviare C0 a 39.237 da solo dopo la verifica sul login. Prima di CN e CR l’operatore verifica sul nodo di calcolo l’ammissione del genitore, il superamento del preparatorio su quattro rank e il primo vero aggiornamento. Ogni seconda fase richiede il successo e l’archiviazione della prima dello stesso braccio. Ripetere la cautela sul primo passaggio al decay. Una discrepanza locale ferma la relativa catena e conserva le prove. Se emerge un possibile problema comune (input, lettore, codice, profilo, storage), sospendere gli invii interessati e avvisare Simone e GPT. In caso di timeout, allarme, interruzione, invio ambiguo, archivio incompleto o controllo fallito, riconciliare il ledger e diagnosticare prima di qualsiasi altra decisione. Niente ripartenze da zero, riuso degli ID o retry automatici.
