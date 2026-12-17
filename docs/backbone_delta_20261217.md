# Ramo temporale locale per la posa a 49.046 passi

**17 dicembre 2026 · Candidato scientifico verificato su CPU.** Codice `8dbc1552`, base `02cb354d`. Simone ha scelto il risultato a **49.046 aggiornamenti**. La lettura a 19.618 è intermedia. I punteggi intermedi non cambiano la durata né selezionano una versione. Claude ha approvato il pacchetto operativo `654ae34e` con [condizioni e controlli](backbone_delta_execution_20261217.md). Simone ha [approvato i criteri C-1](https://github.com/simonebenatti/wearusfm/blob/bef7ae04e71b49b88aec96806176450fa11bc3bb/docs/decisioni.md#L8495). Ripresa manuale alla disponibilità di Leonardo.

## Confronto

Un solo nuovo pretraining completo del 30M, dal passo zero, con la stessa inizializzazione delle parti comuni di C0. Si allenano insieme tokenizer, encoder locale, Perceiver, entrambi i percorsi del backbone, decoder e teste attive. Il teacher segue lo studente con EMA. La sola aggiunta è `model.temporal_delta=true`. Riutilizzare C0 a pari passo dopo verifica di ricevute, identità del checkpoint, dati e flusso. Un innesto su pesi già allenati darebbe al candidato un'esposizione diversa.

| Passo | Uso |
|---|---|
| 5.000 | Controllo tecnico della progressione e della ripresa |
| 19.618 | Confronto intermedio con C0 e contesto descrittivo CN/CR alla stessa dose |
| 39.237 | Stato prima della discesa del learning rate |
| **49.046** | **Confronto principale con C0 alla fine della discesa** |

La [configurazione completa](../results/infra/backbone_delta_20261217/config_49046.json) deriva dalla [ricetta di C0](../scripts/release/contrastive_extension_recipe.py). T100-G, tokenizer da 100 ms con GELU e passo 25 ms, RMS 100 ms e spettro rapido 125 ms. Stesso manifest, partizioni, maschere, seme 0, batch globale 32, quattro processi, AdamW, picco 10⁻⁴, clipping 1 e WSD unico con warmup di 1.962 passi. Posa 1, ancore 0,2, JEPA 0. Si conserva il proiettore del controllo. I coefficienti calibrati in configurazione sono inattivi perché [C0 assegna zero a entrambe le contrastive](../src/wearusfm/training/contrastive_objectives.py#L102).

La [lettura della ridge a 19.618](../results/infra/contrastive_targets_20261118/evaluation_19618_20261216/cn_cpu_recovery_20261217/README.md) dà riduzioni di E_dyn pari allo 0,266% per CN e allo 0,219% per CR. Entrambi gli intervalli simultanei comprendono zero. Il recupero CPU di CN dopo il timeout rimane descrittivo. I risultati a 49.046 restano aperti. Se emergesse un beneficio contrastivo a dose lunga, valutarne la combinazione separatamente. Il vecchio T100-G 49k aveva target 25/50 ms e rimane un confronto storico.

## Intervento e ipotesi

La [diagnostica delle traiettorie](https://github.com/simonebenatti/wearusfm/blob/6c379c1a/results/infra/trajectory_pose_20261216/README.md) trova estremi compressi e instabilità in quiete. La diagnosi non identifica lo strato responsabile. La ridge istantanea storica all'uscita del Perceiver dà E_dyn 1,032. Resta da capire se addestrare un lettore locale non lineare insieme al resto del modello permetta di estrarre o apprendere variazioni rapide utili.

Per ciascuno dei 64 latenti si calcolano gli ultimi tre incrementi, da t−3 a t. I quattro centri distano complessivamente 75 ms. I filtri sono condivisi fra latenti e campioni. La [Conv1D](../src/wearusfm/model/backbone.py) combina 384 ingressi su tre incrementi in 64 uscite, poi GELU e una proiezione lineare 64 → 384. Nessun bias. La proiezione finale parte a zero. Il contributo si somma all'uscita degli otto blocchi globali prima della LayerNorm finale. La testa di posa continua a leggere la media dei latenti per prevedere 20 angoli. Anche il decoder e i lettori ricevono il backbone modificato.

Un ingresso costante dà correzione nulla. Padding, intervalli di posizione e istanti privi di canali visibili interrompono il supporto. Per le prime tre patch e fino a quattro istanti consecutivi validi lavora solo il percorso globale. L'ultima patch può ricevere la correzione senza ulteriori patch future. Il tokenizer centrato e il Transformer bidirezionale mantengono il contesto offline. La latenza del [replay](https://github.com/simonebenatti/wearusfm/blob/56e0008c/results/infra/pose_streaming_20261216/README.md) è una questione distinta.

I quattro centri con finestra da 100 ms coprono nominalmente 175 ms, da −125 a +50 ms attorno all'ultimo centro. Il [front-end](../src/wearusfm/model/frontend.py) include anche 100 ms di contesto per lato per l'anti-aliasing. La porzione di segnale potenzialmente letta arriva così da −225 a +150 ms, a meno di bordi e campioni azzerati. I 175 ms non sono un limite rigido alla dipendenza dal segnale. La latenza del sistema intero non è ricavabile da questi intervalli.

## Come leggere il risultato

1. **Principale**. Confrontare la PoseHead nativa del teacher EMA a 49.046 con la stessa testa di C0 a 49.046. Riportare E_dyn di entrambi, riduzione relativa 100 × (1 − E_dyn del candidato / E_dyn di C0), MAE in gradi e differenze appaiate sui 15 utenti di sviluppo. Usare il [supporto della posa reale](https://github.com/simonebenatti/wearusfm/blob/66a7473f/docs/reviews/real_pose_paired_results_20261216.md), medesime registrazioni, giunti, maschere e ritaglio [6,154). Verificare l'identità delle righe prima di aggregare. Ricampionare gli utenti congiuntamente, 2.000 repliche, seme 20261102, IC95%. Un solo seme di training. Nessuna inferenza sul test ufficiale.
2. **Diagnostica**. Riutilizzare le definizioni della linea 2 per errore ai minimi e massimi reali, escursione sincrona, abbinamento degli avvii cinematici, avvii stimati senza coppia e oscillazione in quiete. Distinguere il movimento utile dal rumore, riportando anche la variabilità fra utenti. Un'escursione libera maggiore da sola non basta. Gli angoli non datano direttamente l'inizio della contrazione elettrica.
3. **Leggibilità**. Tenere separata la ridge a encoder congelato della linea 3, con lo stesso sottoinsieme train, selezione di α e supporto della [valutazione a 19.618](contrastive_eval19618_20261216.md). Confrontare la stessa lettura alla stessa dose. A 19.618 produrre anche questa lettura per il confronto con C0/CN/CR. Nessuna sottrazione fra una ridge e la testa nativa.

## Verifiche e limiti prima del rilascio

- [Prova di inizializzazione](../results/infra/backbone_delta_20261217/initial_cpu.json) del 30M completo su un secondo sintetico a 2 kHz. Sul Mac pesi comuni, RNG CPU e uscita del backbone sono identici bit per bit. Con il proiettore si passa da 28.559.133 a 28.657.437 parametri, +98.304. **L'impronta locale di C0 differisce da quella archiviata su Leonardo**. Ripetere `scripts/backbone_delta_check.py --require-cohort` sul profilo di produzione e verificare lo stato comune alla creazione effettiva. Se diverge, diagnosticare prima del training. Registrare separatamente il nuovo hash completo.
- Il candidato ha 272 tensori trainabili, il confronto storico ne ha 270. Servono un inventario dedicato, un controllo su quattro processi GPU e un benchmark di memoria, tempo, ordine dei dati, gradienti, EMA e continuità alla ripresa. Mantenere integri gli script e le verifiche di rilascio della campagna esistente. Controllare sui dati train se i cambi di canali parzialmente mascherati generano falsi transitori.
- **Stima orientativa**. C0 ha usato 5.349 + 15.149 secondi su quattro GPU fino a 19.618. Aggiungendo le [stime delle due continuazioni](contrastive_49046_plan_20261216.md) di 22,59 e 11,29 GPU-ore, si ottengono circa 56,7 GPU-ore, ossia 14 h 10 su quattro GPU, e circa 453 ore locali. Esclusi sovraccosto della Conv1D, coda, benchmark e valutazioni. Fissare preventivo e tetti del candidato dai tempi misurati prima del rilascio.
- Il loader campiona finestre. I 49.046 aggiornamenti non garantiscono la lettura di ogni registrazione. Verificare disponibilità e identità degli input per la durata effettiva, mantenendo separato il piano di conservazione. [Regole di conservazione CINECA](https://docs.hpc.cineca.it/hpc/hpc_data_storage.html).

## Riproduzione locale

Eseguire con l'ambiente `wearusfm-tok` dalla radice del worktree. Il primo comando di verifica stampa l'esito locale anche quando non coincide con la coorte di produzione. La modalità `--require-cohort` in quel caso termina con errore.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts
python -B scripts/backbone_delta_check.py
python -B scripts/backbone_delta_check.py --config | cmp - results/infra/backbone_delta_20261217/config_49046.json
python -B -m pytest -q -p no:cacheprovider tests/cpu/test_backbone_delta.py
GLOO_SOCKET_IFNAME=lo0 python -B -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_runtime.py::test_global_full_model_gradients_match_ddp_with_rank_without_pose tests/cpu/test_contrastive_training_warmup.py
```

Le 12 prove dedicate includono un oracolo temporale esplicito, il gradiente con supporto locale esatto, maschere, avvio a zero, aggiornamento dei pesi, ricetta e ripresa sintetica. Le sei prove distribuite su CPU includono il confronto del nuovo ramo su quattro processi con il batch unico, anche con processi privi di posa. Nessun dato EMG reale è stato usato per addestrare il candidato.
