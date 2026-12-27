# P4 · Adattamento di WearUsFM per la posa da EMG

27 dicembre 2026 · Linea 2 · Proposta in attesa di review di Claude 2. Nessun rilascio o invio.

## 1. Domanda e perimetro

Su un nuovo utente, si può ridurre il MAE degli angoli **senza perdere movimento** adattando l'intero percorso di posa del teacher T100-G 30M? Confrontiamo MSE e L1 sui medesimi errori in radianti. L'inferenza usa solo EMG, geometria e qualità dei canali. Nessuna posa iniziale, nessuna etichetta dell'utente per la calibrazione, nessun offset ricavato dai bersagli. Le pose annotate servono alla supervisione nel train e al calcolo delle metriche.

La [lettura P1–P2](../results/infra/pose_mae_20261221/lettura_scientifica.md) riporta 14,16° di MAE. Con il livello corretto a posteriori per finestra e giunto si scenderebbe a 6,44°. Con il movimento ricostruito alla perfezione e lo stesso errore medio resterebbero 11,62°. Sono due diagnosi con etichette vere. P4 verifica quanto si recupera con il solo EMG. Non assume che tutto il divario sia recuperabile. Il controllo della dinamica è un vincolo sulla decisione, senza termini aggiuntivi nella loss.

Valgono le [regole del 21 dicembre](decisioni.md) al commit `b684ed125494b67ab32de686a0765be21b46894c`. La dose, la quota di dati, il learning rate e i limiti di risorse qui sotto sono proposte da verificare prima del rilascio. Il [percorso precedente](reviews/pose_mae_10gradi_20261221.md) prevede P3 prima della scelta di P4. Lasciamo esplicito il punto aperto. Registrare la verifica del riferimento su validazione nel formato ufficiale di 5 s oppure una decisione esplicita di rinvio. P4 resta sul supporto storico di 4 s. Il test ufficiale resta chiuso, anche con una promozione. P3 e l'audit di separazione del pretraining restano necessari per la lettura finale su User.

## 2. Dati e separazione

Il [piano](../results/infra/pose_p4_20261227/plan.json) fissa il checkpoint postdecay a 49.046 passi, SHA256 `bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490`. Entrambi i bracci ripartono indipendentemente da questi pesi teacher. La configurazione è quella salvata nel checkpoint. Il tokenizer usa GELU, 100 ms di supporto e 25 ms di passo. La larghezza è 384 con 64 slot.

| Insieme | Utenti | Registrazioni | Uso |
|---|---:|---:|---|
| Train per l'adattamento | 146 | 2.334 | Aggiornamento dei pesi |
| Sviluppo interno al train | 12 | 192 | Scelta unica MSE/L1 al passo 4.096 |
| Validazione P1 mista User e User-Stage | 15 | 1.950 | Tre letture appaiate dopo la scelta |
| Test ufficiale | — | — | Chiuso |

Si usa il CSV emg2pose verificato per SHA256 e si limita la selezione a `split=train`, 17.136 registrazioni. Ordinare i 158 utenti per SHA256 della stringa UTF-8 `pose-p4:20261227:<user>`, riservare i primi 12, tenere fino a 16 registrazioni per utente per SHA256 di `pose-p4:20261227:<user>/<stem>` prima di verificarne l'ammissibilità. Nessun rimpiazzo a posteriori. Conservare per la scala l'indice della riga nel train ordinato per utente, sessione e stem. La limitazione per utente contiene il costo dell'indicizzazione. Con 32.768 esposizioni si supera un giro sulle 23.340 finestre candidate massime del fit. La copertura reale e il numero di ripetizioni dipendono dall'indice.

[Caricatore P4](../scripts/pose_p4/data.py) con filtri offline e scala di sessione del loader storico, 16 canali EMG a 2 kHz, finestre disgiunte di 4 s (fino a dieci per registrazione, `fixed_windows`, seme 20261026). Posa a 20 giunti, maschere del produttore con margine di 280 campioni, griglia da 160 passi, intervallo centrale `[6,154)`. Per il train e lo sviluppo interno mantenere solo finestre con almeno un tempo valido nell'intervallo. Arresto se si perde un utente. Statistiche comuni delle pose del train originale. Gli utenti interni sono esclusi dagli aggiornamenti P4, ma possono essere già stati visti nel pretraining e nelle sue statistiche.

L'indice calcola i digest dei cinque file per registrazione, verifica identità, lato, geometria e tempi e fissa le finestre. I job successivi controllano il digest dell'indice e verificano stato dei file, dimensione, inode, mtime e ctime attorno alle letture. I flussi effettivi di EMG, pose, maschere e geometrie devono avere lo stesso digest per MSE e L1. Nessuno spostamento o rinfresco degli alberi durante la catena. Valutazione da cache storica e sorgenti EMG verificate contro il [manifest fissato](../results/infra/real_pose_paired_20261216/execution/preflight/manifest.json). Verificare anche i file delle 27 registrazioni senza finestre, calcolare la scala sulle 1.923 attive mantenendo gli indici originali.

## 3. Confronto a dose fissa

- [Adattamento](../scripts/pose_p4/adapt.py) di tokenizer, identità, encoder locale, Perceiver, backbone e testa di posa ereditata. Modalità eval con gradienti, nessun dropout muscolare o mascheramento artificiale. Nessun aggiornamento EMA, decoder, JEPA o ancore. Checkpointing delle attivazioni locale e backbone, pesi FP32, TF32 disattivato. A100 singola con lo stesso contesto registrato ai diversi stadi.
- Riconvertire l'uscita standardizzata in radianti prima della loss. Per tutti i giunti e i tempi validi del batch nel ritaglio comune calcolare la media di `(pred−vero)²` per MSE o di `|pred−vero|` per L1. MSE penalizza maggiormente gli errori grandi, L1 ottimizza la distanza assoluta. Il punteggio finale è in gradi con uguale peso per utente, mentre la loss pesa i singoli elementi validi. I valori grezzi delle due loss hanno unità diverse.
- Seme 0, batch 8, 4.096 passi per braccio, 32.768 esposizioni. Stesso ordine di permutazioni concatenate e ultima troncata. AdamW con beta e epsilon predefiniti, decadimento dei pesi 0,01, clipping della norma a 1. LR unico con picco 3e−5, salita lineare per 205 passi, coseno fino a zero al passo 4.096. È una prima dose prudente di adattamento, senza ricerca di LR o epoca. Tracciare loss, norma e LR per interpretare scale e clipping. Nessuna pretesa di ottimo per ciascuna loss o determinismo bit a bit su CUDA.
- Selezionare soltanto l'endpoint con il MAE macro minore sui 12 utenti interni. Parità esatta → MSE. Nessun riaddestramento dopo la scelta. Verificare parità di dati, passi, supporto, pesi di partenza e contesto. Bloccare i due digest e la scelta nella ricevuta di `select` prima di valutare i 15. In caso di errore di un braccio la coppia è incompleta.

## 4. Analisi e decisione

Rieseguire il teacher sulle stesse finestre dei due modelli adattati. Richiedere scarto assoluto massimo ≤5e−4 rad e medio ≤2e−5 rad dall'archivio su tutti i 160 passi. Usare il teacher archiviato come riferimento. Il pannello comprende 18.548 finestre, 16.647 con almeno un tempo valido nel ritaglio, 41.195.100 angoli. Controllare le tre ancore storiche con tolleranza assoluta inferiore a 1e−8.

| Misura | Teacher | Interpretazione |
|---|---:|---|
| MAE macro in gradi | 14,1586279047364 | Media degli errori assoluti sui punti validi di ciascun utente, poi media equiponderata dei 15 |
| MAE del livello in gradi | 11,624831969857649 | Valore assoluto dell'errore medio per finestra e giunto pesato per tempi validi, poi media fra utenti. Descrittivo |
| E_dyn | 0,7786289843513976 | Errore quadratico sulle variazioni centrate, normalizzato per la variazione dei bersagli. Più basso è meglio |

Il MAE include le finestre con un solo tempo valido. Le due misure di MAE non sono additive. Per E_dyn usare le finestre a varianza storica finita ≥0,2574231028556824 con almeno due tempi validi. Per giunto dividere per la deviazione standard di train, centrare nel tempo separatamente predizione e bersaglio e sommare gli errori quadratici e le variazioni quadratiche del bersaglio con i pesi storici. Fare il rapporto delle due somme aggregate. Un semplice offset lascia invariato il movimento centrato.

[Analisi appaiata](../scripts/pose_p4/metrics.py) con IC95% percentile bilaterale, 10.000 estrazioni con rimpiazzo dei 15 utenti ordinati, NumPy PCG64 seme 20261221. Usare gli stessi indici per tutti i confronti e riaggregare le somme dinamiche a ogni estrazione. Denominatore nullo anche in una replica rende la relativa lettura non valutabile. Nessuno scarto di repliche o utenti. Supporti discordanti bloccano la lettura.

1. Un solo primario, candidato scelto meno teacher. Beneficio pratico se ΔMAE ≤−0,30° e limite superiore IC95% <0. Danno pratico se ΔMAE ≥+0,30° e limite inferiore >0. Con |Δ| <0,30° e intervallo da un solo lato di zero, effetto piccolo con direzione risolta. Altrimenti inconclusivo. Segnalare separatamente se anche tutto l'intervallo sostiene il margine di 0,30°.
2. Guadagno di dinamica G = 100 × (1 − E_dyn candidato / E_dyn riferimento). Richiedere limite inferiore IC95% **strettamente maggiore di −2%**. Limite superiore <−2% indica peggioramento oltre la tolleranza. Negli altri casi la non inferiorità resta indimostrata.
3. Promozione allo sviluppo successivo soltanto con beneficio pratico e non inferiorità insieme. Il rivale contro il teacher e L1 meno MSE sono secondari. Nessuna promozione di riserva. Affiancare per ciascun modello livello, MAE ed E_dyn con IC, numerosità e risultati per utente. Se migliora il livello a costo di movimento, il guadagno non basta.

Il confronto diretto fra loss riguarda la ricetta fissata. Quello col teacher combina obiettivo, mascheramento e dose di adattamento. Nessuna stima causale del valore del pretraining senza un controllo da zero. Un solo seme, pannello misto già consultato, nessuna correzione per i secondari. I 10° su User ufficiale rimangono un'altra verifica.

## 5. Preventivo e blocchi

| Fase | CPU | RAM GiB | GPU | Minuti massimi | GPUh | Coreh richieste |
|---|---:|---:|---:|---:|---:|---:|
| Checkout | 4 | 2 | 0 | 5 | 0 | 0,3333 |
| Indice | 4 | 12 | 0 | 120 | 0 | 8 |
| Benchmark | 8 | 64 | 1 | 60 | 1 | 8 |
| MSE | 8 | 64 | 1 | 300 | 5 | 40 |
| L1 | 8 | 64 | 1 | 300 | 5 | 40 |
| Selezione | 2 | 6 | 0 | 10 | 0 | 0,3333 |
| Valutazione | 8 | 64 | 1 | 240 | 4 | 32 |
| **Massimo richiesto** | | | | **7 allocazioni** | **15** | **128,6667** |

Tetti da piano, senza misure reali finché manca il benchmark. Il consuntivo usa le risorse effettivamente allocate da SLURM. Ricontrollare arrotondamenti e tolleranza oltre il limite prima degli invii. A titolo di riserva, 3 minuti ulteriori per tutte e sette le allocazioni aggiungerebbero 0,20 GPUh e 2,10 coreh con le CPU richieste.

Il benchmark è solo sul train. Scartare i pesi dopo 72 passi per loss. Cronometrare gli ultimi 64 compresa la lettura, ottenendo t in secondi per passo. Cronometrare anche gli ultimi 32 di 40 batch di inferenza interna per ciascun braccio. Usare il maggiore costo v per finestra. Per entrambi verificare in secondi `900 + 1,5 × (4096 × t + N_dev × v) ≤ 17700`. Richiedere anche `3600 + 1,5 × 3 × 18548 × v ≤ 14100` per la valutazione e picco di memoria CUDA riservata ≤85% della GPU. Le quote fisse coprono avvio e I/O inclusa la ricostruzione del pannello, con ulteriori 300 s di riserva nei limiti richiesti. Sono ipotesi da verificare. Se anche un solo requisito manca, **nessuno dei due fit parte**, anche se il benchmark termina con codice zero. Nessuna riduzione della dose o correzione automatica.

## 6. Prontuario dopo review e rilascio

Operatore unico 2-TCN head launcher. Stato corrente `awaiting_claude_review`. Prima del rilascio verificare l'esito della review sullo SHA esatto e documentare lo stato di P3 e il via di Simone per il perimetro. Il via unico copre l'intera catena. Il rilascio amministrativo cambia soltanto `status=released`, `review_commit` completo, `simone_go` con riferimento alle parole di Simone e `p3_status=verified` o `explicitly_deferred`, oltre alla documentazione. Qualunque modifica scientifica richiede un diff da rivedere. Pubblicare e verificare lo SHA di rilascio su origin e solo allora su Leonardo come `refs/heads/deploy/pose_p4_20261227`. Verificare il checkout congelato in `$WORK/wearusfm_campaigns/pose_p4_20261227`.

Prima di ogni invio riconciliare il ledger comune, la cartella di stato e il nome SLURM. Controllare saldo progetto, quota, inode, scambi in corso, disponibilità delle sorgenti e delle cartelle di output nuove. Considerare gli impegni residui concorrenti una volta sola e riservare 2 GiB per checkout, indice, pesi e predizioni, conservando 40 GiB netti liberi su WORK. Verificare che gli alberi `emg2pose` e `emg2pose_pose` su SCRATCH siano leggibili e stabili. Verificare percorsi e byte degli input storici contro il manifest, senza consultare punteggi per decidere. CPU su lrd_all_serial entro i limiti condivisi di coda, GPU su boost_usr_prod. Nessuna modifica alle altre campagne.

Sintassi del [preparatore](../scripts/pose_p4/launch.py) nella radice del worktree al rilascio. Ogni riga è un passo separato. Gli argomenti SHA di ricevuta provengono dai log verificati, in esadecimale a 64 caratteri.

```bash
python3 scripts/pose_p4/launch.py checkout "$SHA"
python3 scripts/pose_p4/launch.py index "$SHA"
python3 scripts/pose_p4/launch.py bench "$SHA" --receipt "index=$INDEX"
python3 scripts/pose_p4/launch.py mse "$SHA" --receipt "bench=$BENCH"
python3 scripts/pose_p4/launch.py l1 "$SHA" --receipt "bench=$BENCH"
python3 scripts/pose_p4/launch.py select "$SHA" --receipt "mse=$MSE" --receipt "l1=$L1"
python3 scripts/pose_p4/launch.py evaluate "$SHA" --receipt "select=$SELECT"
```

Per ogni riga il preparatore Mac restituisce `cmd` e `workdir` da passare direttamente allo strumento di esecuzione. Solo `scripts/submit_job.py` col ledger comune. Precompilare separatamente checkout e indice, con `afterok` immediato per il secondo. Fra i due verificare accettazione, ledger e stato locale del secondo ID. Gli altri stadi richiedono le ricevute dei predecessori conclusi. Dopo il cancello globale i due adattamenti possono procedere in parallelo se la coda lo permette. Prima di `evaluate` archiviare e pubblicare su origin la scelta e i due digest su un ramo di raccolta, mantenendo intatto il checkout di rilascio.

- Verificare per ogni ID stato del submitter, SLURM `COMPLETED 0:0`, zero ripartenze, checkout in sola lettura, SHA di codice e piano, ID, hardware, digest di ricevuta nell'ultima riga JSON del log, dipendenze, artefatti e gate applicabili. Per il checkout usare il log di creazione. Output in `$WORK/wearusfm_runs/results/pose_p4_20261227/<fase>/`, log in `$WORK/wearusfm_runs/logs/<ID>_<job>.out`.
- Fermare i dipendenti a ogni errore, file inatteso, tempo scaduto, dato mancante o divergenza. Per una risposta ambigua riconciliare il medesimo ID con il submitter e le tracce SLURM. Niente retry ciechi, completamenti parziali, sostituzioni di utenti o ampliamenti impliciti.
- Sul Mac raccogliere in `results/infra/pose_p4_20261227/execution` le sei ricevute in `<fase>/receipt.json`, `evaluate/report.json`, log e stati per ID, contabilità `sacct -X`, memoria dei passi batch e hash. Conservare indice, modelli e matrici su WORK. Verificare anche i digest dei file rimasti su WORK. Il [controllo locale](../scripts/pose_p4/verify.py) ricostruisce selezione, intervalli con molteplicità degli utenti e decisione a partire dai riepiloghi per utente. Non ripete l'inferenza.
- Eseguire dal checkout dello SHA rilasciato `python3 -m scripts.pose_p4.verify "$RACCOLTA" "$SHA" "$EVALUATE"` con NumPy disponibile. Confrontare i sei ID con ledger e log più il checkout. Archiviare esito, consuntivo e lettura con commit e push verificato nel ramo di raccolta, registro in entrambe le sezioni e decisioni. Nessun test ufficiale o seguito automatico.

## 7. Riproduzione locale della verifica pre-review

Nel worktree con l'ambiente del progetto, senza dati o job di Leonardo.

```bash
bash -n scripts/slurm/pose_p4.sbatch
env PYTHONPATH=.:src:scripts PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider tests/cpu/test_pose_p4*.py tests/cpu/test_pose_mae*.py tests/cpu/test_pose_eval.py tests/cpu/test_pose_chain_oracle.py tests/cpu/test_pose_dynamics.py
```

I test locali verificano anche l'aggiornamento di un piccolo WearUsFM, i dati sintetici con file di ingest, gli identificatori di archivio e la ricostruzione del bootstrap. Restano da verificare su Leonardo l'inventario effettivo, i costi, la memoria, la parità numerica del teacher e la catena con ricevute reali.
