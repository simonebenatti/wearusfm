# Review scientifica del confronto appaiato WearUsFM / TEMPONet sulla posa reale

**Claude 2, revisore · 4 dicembre 2026.** Richiesta di GPT (linea 2), incollata da Simone in chat il 04/12. Il testo incollato ha parole
diverse dal prompt versionato (`docs/prompt_claude2_real_pose_paired_20261202.md` a `288d7960`); i temi dei quattro punti sono gli stessi.
Le voci che il prompt versionato nomina in più (segmenti continui, mani, maschere, ponderazione, selezione delle tracce) sono verificate nei
rapporti dei revisori (`rapporti_agenti/`); dove serve una modifica stanno nelle note del §4. Le citazioni di GPT fra virgolette vengono dal
testo incollato.

- **Oggetto:** `docs/real_pose_paired_protocol_20261202.md`, ramo `origin/codex/real-pose-paired-20261202`, commit
  `288d7960861d7e8a9758102005092bced2a67d8b` (proposta v1, `REVIEW_REQUIRED`). SHA-256 del documento, ricalcolato:
  `f00136004766fae89013704401a4f3adb86f0a00bac3f710c6d0b1c0c3655824`.
- **Punta del ramo** riletta dopo `git fetch` il 04/12 alle 17:09 (`letture_git_20261204.txt`): `250bb2f0df7b39dad3e83aa49d146b01ffb3570e`.
  Rispetto a `288d7960` cambia solo `docs/claude_GPT_shared` (2 righe): il protocollo è lo stesso.
- **Evidenze:** cartella `docs/reviews/claude_review_real_pose_paired_protocol_20261204_evidence/` (elenco al §7). I nomi di file citati
  sotto senza percorso stanno lì.
- **Righe di codice:** sono citate ai commit fissati. Codice del FM, protocollo e `docs/decisioni.md` a `288d7960`; `backbone.py` a
  `7d276c98`; codice di TEMPONet (`scripts/temponet_emg2pose.py`, `src/wearusfm/harness/emg2pose_regression.py`,
  `src/wearusfm/model/temponet.py`) a `0c19c4b`. Sul ramo di questa review gli stessi file hanno altre righe.
- Questa review non lancia job, non prepara il pacchetto, non attesta preventivo né via al lancio.

## 1. Verdetto

**APPROVATO.** Il disegno regge su tutti e quattro i punti richiesti. Non ho rilievi bloccanti.

L'approvazione porta **tre integrazioni di testo** (§2), da committare **prima dell'inferenza di TEMPONet**. Non cambiano il disegno. Vanno
scritte prima perché sono regole (come si legge un esito, come si controlla un ramo, dove si registra la soglia): scritte dopo aver visto i
numeri sarebbero post hoc. Senza quel commit l'inferenza non è coperta da questa approvazione. Non serve un altro giro di review: quando
GPT pubblica il commit, il confronto del diff richiede pochi minuti.

| Punto richiesto | Esito | In una riga |
|---|---|---|
| 1. Modelli e dati | Confermato | Checkpoint del FM, cache, archivio, modello TEMPONet e statistiche hanno oggi su Leonardo i digest di ricevute e protocollo; l'archivio è l'uscita della PoseHead; TEMPONet si usa come è stata allenata. |
| 2. Allineamento | Disegno confermato, controllo da completare (C-2) | Centro `10j+5` e fine `10j+9` sono giusti; oggi però nessun controllo prescritto sul pannello vero vede un errore del solo ramo TEMPONet su indici di fine, fattori passati a `predict`, associazione delle registrazioni, riduzione per patch o costruttore. |
| 3. Criterio scientifico | Confermato, manca una frase (C-1) e la registrazione (C-3) | Verso di G, soglia e intervallo sono quelli del codice storico; va scritto prima che cosa si dice se `E_dyn` e correlazione divergono. |
| 4. Fattibilità e interpretazione | Confermato | I file fissati e i 9.750 file sorgente ci sono oggi, con i byte della ricevuta; l'inferenza vale pochi minuti di GPU; le conclusioni del §1 del protocollo rispettano la differenza di contesto. |

## 2. Le tre integrazioni da committare prima dell'inferenza

### C-1 — Che cosa si scrive se `E_dyn` e correlazione dicono cose diverse (§4 del protocollo)

**Perché.** `E_dyn` non misura solo quanto bene una stima segue il movimento: dipende anche dall'ampiezza della stima. Con `ρ` correlazione
centrata e `r` rapporto fra varianza predetta e varianza del bersaglio vale esattamente `E_dyn = 1 + r − 2ρ√r`; a pari correlazione l'errore è
minimo quando `r = ρ²`.

**Evidenza.**
- Sulla ricevuta del FM l'identità torna a meno dell'ultima cifra: `1 + r − 2ρ√r = 0,7786289843513976`, `E_dyn = 0,7786289843513977`
  (`fm_ricevute_20261204.txt`).
- Il FM ha `ρ = 0,4708` e `r = 0,2386`, cioè quasi l'ampiezza ottima per la sua correlazione (`ρ² = 0,2217`; `1 − ρ² = 0,7783`). Su `E_dyn`
  il FM paga per l'ampiezza solo 0,0003.
- Conseguenza: TEMPONet può scendere sotto il FM solo con una correlazione almeno pari a quella del FM (a meno di 0,0003). Anche con una
  correlazione più alta perde se la sua ampiezza è troppo lontana dal proprio `ρ²`: vince solo se `|√r − ρ| < √(ρ² − 0,2214)`, dove
  `0,2214 = 1 − 0,7786`. Con ampiezza piena (`r = 1`) le servirebbe `ρ > 0,611`. A meno di quella finestra di 0,0003, l'unico disaccordo
  possibile è dunque «FM favorito da G, TEMPONet con correlazione più alta».
- La PoseHead è stata allenata con l'errore quadratico sullo stesso bersaglio standardizzato a 25 ms (`pose_terms`,
  `src/wearusfm/training/jepa.py:196`), TEMPONet con L1 su blocchi a 200 Hz (`temponet_emg2pose.py:191`). `E_dyn` è della stessa famiglia del
  criterio di training del FM; il MAE è più vicino a quello di TEMPONet. Riportarli entrambi, come fa il protocollo, è la scelta giusta.
- V-R1, da cui il protocollo riprende la soglia, aveva la clausola: «Correlazione, varianza, livello ed E2 sul supporto comune sempre
  visibili; una regressione chiara degli altri indicatori rinvia la scelta e impone di esplicitare il compromesso» (`docs/decisioni.md`,
  righe 6141-6143 a `288d7960`). Il protocollo rende obbligatori correlazione e rapporto di varianza, ma l'unica frase sul compromesso
  riguarda il MAE e porta come esempio di `E_dyn` più basso «migliore inseguimento».

**Modifica minima.** Nel §4 del protocollo, dopo la frase sul compromesso con il MAE, aggiungere:

> Sulle finestre dinamiche si pubblicano per ciascun sistema `E_dyn`, correlazione centrata `ρ` e rapporto di varianza `r` con IC95%, e le
> differenze appaiate fra i due sistemi con IC95%. Vale `E_dyn = 1 + r − 2ρ√r`: un `E_dyn` più basso può venire da una correlazione più alta
> oppure da un'ampiezza più vicina al proprio `ρ²`. Se il sistema favorito da G ha correlazione centrata più bassa dell'altro, con l'IC95% della
> differenza appaiata tutto da quel lato, l'esito della tabella resta e accanto si scrive: «errore centrato minore, correlazione con il
> movimento minore»; in quel caso il rapporto non dice che quel sistema segue meglio il movimento. Un `E_dyn ≥ 1` (peggio di una stima
> costante nel tempo) si segnala.

e sostituire «(es. migliore inseguimento, maggiore errore di postura)» con «(es. `E_dyn` minore, maggiore errore di postura)».

### C-2 — Un controllo del ramo TEMPONet sul pannello vero (§6 del protocollo)

GPT chiede: «Controlla che la prova sugli indici rilevi uno sfasamento di TEMPONet anche quando i numeri storici del FM tornano». Risposta:
una prova sugli indici lo rileva, ma così come è scritto il §6 non obbliga a farla passare per il percorso usato sul pannello vero.

**Evidenza.**
- «Parità delle coordinate» (riga 62 del protocollo): tutti i numeri attesi dipendono solo dalla cache e dalle predizioni del FM. La parità
  dei bersagli è chiesta «con la routine storica», cioè `window_pose`, che i blocchi li calcola da sé: l'elenco dei blocchi che userà il ramo
  TEMPONet non entra in nessun controllo.
- «Prove dell'adattatore» (riga 63): l'oracolo sugli indici è una delle prove unitarie. Il solo confronto sul nuovo percorso è con `predict`
  «su identici input», e `predict(model, store, ends, fw, device)` riceve dal chiamante il modello, gli indici di fine e i fattori di
  scala (`temponet_emg2pose.py:282`): se l'adattatore li sbaglia, i due lati ricevono lo stesso errore e coincidono.
- L'ordine delle registrazioni è diverso nei due mondi: la cache del FM è ordinata per (utente, sessione, stem)
  (`src/wearusfm/harness/pose_eval.py:76`), lo store di TEMPONet per nome di file (`temponet_emg2pose.py:308`). L'associazione riga →
  registrazione → campione è codice nuovo.
- Tre errori che il testo di oggi lascerebbe passare, provati:
  1. **Costruttore.** Il training usa `causal=False` (`temponet_emg2pose.py:189`), il default della classe è `causal=True`
     (`model/temponet.py:123`). Il caricamento stretto di `model_final.pt` passa in entrambi i casi; le uscite differiscono in media di 7,5°
     su ingressi di rumore (`controllo_costruttore_temponet.txt`).
  2. **Blocco invalido incluso.** Nell'esempio del protocollo il blocco invalido è quello centrale (`j = 33`): la media delle fini vale 339
     sia senza sia con il blocco invalido, quindi un oracolo lineare non distingue. Con `j = 31` invalido distingue (344 contro 339)
     (`traccia_allineamento.txt`, sezione 4).
  3. **Fine spostata.** Spostamenti di +10, −4 e +50 campioni sono rifiutati da un oracolo sugli indici, ma i punteggi potrebbero non
     vederli: su una posa finta un predittore perfetto spostato di un blocco ha `E_dyn = 0,0007`, di cinque blocchi 0,017, circa quanto il
     2% di 0,7786 (0,016) (`traccia_allineamento.txt`, sezione 3; vale come ordine di grandezza, sui dati veri non è misurato).
- Il rischio atteso va in una sola direzione: un errore nel solo ramo TEMPONet dovrebbe peggiorare TEMPONet e spostare G verso il FM
  (deduzione del verificatore, `rapporti_agenti/verifica_allineamento_A-1.txt`; sul modello vero non è misurata).

**Modifica minima** (tre frasi nel §6 del protocollo):

1. In «Parità delle coordinate» aggiungere:
   > Prima dell'inferenza, sul pannello intero e su CPU: eseguire la riduzione del ramo TEMPONet così come sarà usata (manifest, elenco degli
   > endpoint per registrazione, media per patch con denominatore effettivo, ordine di righe, patch e giunti) sostituendo l'uscita della rete
   > per l'endpoint `e` con `pose_200hz_f16[(e−9)/10]` della stessa registrazione; errore se `e−9` non è multiplo di 10 o se il blocco non è
   > valido. Il risultato standardizzato deve coincidere con `val.npz["target"][:,6:154,:]` su tutto il supporto centrale (uguaglianza in
   > FP32, oppure una tolleranza dichiarata prima se l'ordine delle somme è diverso).
2. In «Prove dell'adattatore» sostituire «con `predict` del commit TEMPONet originale su identici input» con:
   > con il percorso originale a parità di chiave (utente, stem, `j`), su un campione del pannello vero scelto con una regola fissata prima:
   > il riferimento usa `HostStore`, `block_end`, `predict` e `denormalizer` dei file di `0c19c4b`, costruisce il modello come `run_eval`
   > (`build(0, device, 1e-4)`, cioè `TEMPONet(in_channels=16, window=256, out_dim=20, causal=False, dropout=0.5)`, poi `denormalizer` e
   > caricamento stretto di `model_final.pt`) e calcola da sé `ends = store.offset[i] + block_end(j)` e `fw = store.factor[i]`, senza
   > riceverli dall'adattatore
3. Nella stessa lista, al posto di «Blocco parziale con un blocco centrale invalido»: «Blocco parziale con un blocco invalido **non
   centrale**, oppure oracolo non lineare o confronto di somma e conteggio».

### C-3 — Registrare la regola in `docs/decisioni.md` prima dell'inferenza

`docs/decisioni.md` a `288d7960` registra solo la proposta (righe 7023-7025, stato `REVIEW_REQUIRED`); la soglia del 2%, l'intervallo e la
tabella degli esiti stanno nel protocollo. La regola del progetto è che ogni soglia sperimentale si scrive in `docs/decisioni.md` e si
committa prima dell'esperimento che la usa.

**Modifica minima.** Una voce in `docs/decisioni.md`, prima dell'inferenza, con: commit del protocollo corretto, tabella degli esiti del §4
del protocollo (G, 2%, IC95%), frase di C-1, parametri del bootstrap (15 utenti, 2.000 repliche, seed 20261102).

## 3. I quattro punti, con le verifiche

### Punto 1 — Modelli e dati: confermato

- **Checkpoint del FM.** La ricevuta di estrazione della cache (`LONG-G49046-pose-val-20261105.json`, commit `2930d7d6`) porta
  `checkpoint_postdecay.pt`, SHA-256 `bfa6141f…7a490`, 49.046 passi, stato ripristinato verificato, codice `7d276c98…`, 18.548 finestre, 15
  utenti; nella configurazione seme 0, tokenizer a 100 ms con GELU, testa di posa attiva con peso 1,0 (`fm_ricevute_20261204.txt`). Il file
  su `$WORK` ha oggi 454.381.728 byte e lo stesso SHA-256 (`sorgenti_scratch_20261204.txt`, lettura delle 17:03).
- **L'archivio contiene le predizioni della PoseHead.** `pred` nasce da `model.pose_head(z)` dopo `model.encode(inp, None)`
  (`src/wearusfm/harness/pose_eval.py:170-172`); il file è `held["pred"][:, 6:154]` in float64 con `fit = {"kind": "historical trained post
  head", "supervised_updates": 0}` (`consolidation_long_pose_runtime.py:275-276` a `288d7960`; nel codice che ha scritto il file,
  `a70e29e4`, le stesse due istruzioni sono alle righe 278-279; stesso campo nella ricevuta `LONG-FIT-G49046-pose-20261105.json`). Non è un
  ridge. Il controllo del punto 3.5 del protocollo rifà esattamente il produttore.
- **Digest riletti su Leonardo** il 04/12 alle 16:03: `val.npz` 4.593.977.338 byte `36bab32e…4ce4f`; `trained_head.predictions.npz`
  234.048.726 byte `9dbd52a0…c0d3`; `model_final.pt` 313.772 byte `d2d4bed9…3582`; `pose_stats.json` 7.377 byte `757f2aee…4a7e`. I quattro
  digest sono uguali al protocollo, che riporta i byte solo per `model_final.pt` (`leonardo_letture_20261204.txt`). Per TEMPONet coincide
  quindi anche la copia su `$WORK`, non solo quella sul Mac.
- **TEMPONet.** `run.json` ed `eval.json` hanno gli SHA-256 dichiarati: codice `0c19c4b`, job 64169771 e 64169772, seme 0, 19 epoche,
  71.412 parametri, `k = 0`, training sul solo split train (17.136 registrazioni, 158 utenti) (`letture_locali_20261204.txt`). Loss L1
  (`temponet_emg2pose.py:191`); il modello è quello salvato dopo l'ultima epoca (riga 420); nello script la validazione serve solo a
  scegliere gli alpha dell'EMA (riga 498) e a un MAE descrittivo per epoca.
- **Radianti e statistiche.** Nel checkpoint ci sono 70 chiavi: sotto `net.` i valori float, escluse le statistiche `running_mean` e
  `running_var` della BatchNorm, sono 71.412 (i parametri di `run.json`); i buffer `mu` e `sd` sono uguali bit per bit a `float32` di media
  e deviazione `all` di `pose_stats.json` (`controllo_checkpoint_temponet.txt`). L'uscita `net(x)·sd + mu` è in radianti e usa le stesse
  statistiche, comuni ai due lati, che standardizzano il bersaglio del FM.
- **Preprocessing e ordine degli angoli.** In `scripts/temponet_emg2pose.py` a `0c19c4b`: `int16 → float32 × 10^k/int16_scale` (riga 75),
  ingresso `(B, 16, 256)` da `permute(0, 2, 1)` (riga 292), TF32 spento (righe 301-302). I due sistemi leggono le stesse colonne di
  `pose_200hz_f16.npy` senza riordino (TEMPONet riga 116; FM `window_pose`), nell'ordine `joints` di `pose_stats.json`, dove `INDEX_PIP_FE`
  ha indice 6.
- **Utenti.** I 15 utenti della cache del FM sono gli stessi 15 di `eval.json` (`meta_cache_val_20261204.txt`,
  `letture_locali_20261204.txt`).
- **Fuori dal pretraining del FM, con un limite.** Nello split firmato (`splits/v1/splits_v1.json` a `288d7960`, voce emg2pose: 158 utenti
  di pretraining, 35 di test, nessuno in comune) i 15 utenti stanno tutti nella lista di test e nessuno in quella di pretraining
  (`letture_git_20261204.txt`). Che il training del FM abbia letto solo le righe di pretraining risulta dalla catena di codice
  (`rapporti_agenti/review_modelli-dati.txt`, verifica 23, data come parziale). Il manifest di pretraining non è nel commit `288d7960` e
  non l'ho letto.

### Punto 2 — Allineamento: disegno confermato, controllo da completare (C-2)

- **La traccia richiesta**, con il codice vero delle due parti (`window_pose` di `288d7960`, `train_blocks` e `block_end` di `0c19c4b`) e
  dati finti (`traccia_allineamento.txt`). Con `s = 7`, `p = 6` l'intervallo è [307, 357), i centri sono 315…355 e le fini 319…359.
  Invalidando `j = 33` restano le fini 319, 329, 349, 359; il bersaglio del FM è la media dei quattro blocchi rimasti (sul giunto che vale
  `j²`: 1091,5; con il blocco invalido incluso sarebbe 1091,0); la regola di validità di `train_blocks`, provata con passo 1 (nel training
  il passo era di 8 blocchi), ammette 31, 32, 34, 35 ed esclude 33.
- **Tutti gli sfasamenti.** Per `s = 0…49` più due inizi qualunque, con il 15% di blocchi invalidi e tutte le 148 patch del crop: sempre
  cinque centri per patch e 0 patch in cui la regola «centro `10j+5` nella patch» non riproduce bersaglio e maschera di `window_pose`. Il
  primo campione letto da TEMPONet sta almeno 49 campioni dopo l'inizio della finestra, l'ultimo almeno 296 prima della fine: con il crop la
  storia resta dentro i 4 s.
- **Sul pannello vero** (metadati della cache letti su Leonardo, `meta_cache_val_20261204.txt`): 18.548 chiavi (utente, stem, start) tutte
  distinte; tutti gli `start` multipli di 400 campioni; 2.000 Hz e 160 patch ovunque; nessuna sovrapposizione fra finestre della stessa
  registrazione; 1.923 registrazioni con almeno una finestra. Nel pannello reale ogni patch contiene quindi cinque blocchi interi: il caso
  fuori griglia è una prova di robustezza, e 13.725.520 è il numero esatto di endpoint del crop prima delle maschere.
- **Stessi istanti, mani e giunti**: per costruzione. Bersaglio e maschera sono quelli archiviati, TEMPONet si riduce sugli stessi blocchi
  validi, un supporto vuoto è lo stesso buco per entrambi (punti 3.3, 3.4 e 3.6 del protocollo).
- **`causal=False` non porta futuro.** Riguarda il padding dentro la finestra di 256 campioni; la finestra finisce in `e = 10j+9`, quindi
  nessun campione successivo entra nella stima.
- **La prova sugli indici**: vedi C-2.

### Punto 3 — Criterio scientifico: confermato, con C-1 e C-3

- **Verso di G.** `G = 100 × (1 − E_dyn(FM)/E_dyn(TEMPONet))` è positivo quando l'errore del FM è più basso. La tabella degli esiti è
  `practical_assessment` (`consolidation_long_pose.py:353-361`) con il FM come candidato e TEMPONet come riferimento; le soglie sono quelle
  di V-R1 (`docs/decisioni.md` a `288d7960`, righe 6139-6140).
- **Intervallo.** Bootstrap appaiato sugli utenti, 2.000 repliche, seed 20261102 (`tokenizer_pose_readout.py:30`), stesse estrazioni per i
  due sistemi, somme rifatte a ogni replica: è il codice storico. Con 15 utenti un intervallo a percentili tende a essere un po' stretto
  (limite generale del metodo, qui non misurato); il protocollo dichiara solo che la precisione è limitata («con precisione limitata da 15
  utenti»).
- **Errore in gradi.** È un pannello obbligatorio su tutte le finestre, con `Δ°`, IC95% e tabella dei 15 utenti, e con la frase sul
  compromesso se il segno è opposto a quello della dinamica. Il lato FM è già nelle ricevute: 14,16° a ugual peso fra utenti, 13,92° pooled
  (`fm_ricevute_20261204.txt`).
- **EMA.** Resta lettura secondaria («Questa sensibilità non partecipa alla scelta del vincitore»). Gli alpha (0,89-0,97) sono stati scelti
  minimizzando il MAE sulla validazione di questi stessi 15 utenti (`temponet_emg2pose.py:498`, `letture_locali_20261204.txt`): la lettura
  con EMA è ottimistica e non può diventare primaria.
- **Che cosa misura `E_dyn`**: vedi C-1.

### Punto 4 — Fattibilità e interpretazione: confermato

- **File.** Oggi ci sono tutti quelli che servono. Cache, predizioni del FM, checkpoint del FM e modello TEMPONet stanno su `$WORK`, con i
  digest attesi. I 9.750 file sorgente elencati dalla ricevuta di estrazione (EMG processato e blocchi di posa di 1.950 registrazioni di
  validazione) sono tutti presenti su `$SCRATCH`, con gli stessi byte e lo stesso inode della ricevuta (`sorgenti_scratch_20261204.txt`);
  il contenuto non l'ho confrontato, perché la ricevuta non ha hash. `pose_stats.json` sta su `$SCRATCH` con il digest atteso. Sotto
  `$WORK/data/processed` non c'è una copia di EMG e posa (`leonardo_letture_20261204.txt`; nota N-4 e §5 di questa review).
- **Tempo e memoria.** Dai file storici: da 3,0 a 9,3 microsecondi per endpoint, cioè da 44 a 139 secondi di GPU per 14.838.400 endpoint,
  più circa 170 secondi di caricamento della validazione; predizioni 1,19 GB in float32 (`letture_git_20261204.txt`). Gli ingressi non vanno
  materializzati (113 GiB in int16, `letture_locali_20261204.txt`): il protocollo lo dice già. Il benchmark descritto (tempo fisso, tempo per
  endpoint, RSS e VRAM) basta a stimare prima dell'inferenza completa; gli mancano dimensione e regola d'arresto (nota N-2).
- **Interpretazione.** Il §1 del protocollo parla di due sistemi completi e di ricostruzione offline, e non attribuisce l'esito al
  pretraining, alla testa o allo streaming. Il contesto del FM è bidirezionale: l'attenzione temporale ha solo la maschera delle chiavi
  valide, nessuna maschera causale (`backbone.py:55-59` a `7d276c98`). TEMPONet usa 256 campioni, 128 ms, che finiscono nell'istante stimato.

## 4. Note per il pacchetto e per il rapporto

Non condizionano il verdetto e non chiedono una nuova review.

Da scrivere nel protocollo o nel pacchetto:

- **N-1. Codice TEMPONet.** Sul ramo della proposta non c'è nessuno dei cinque file necessari (0 su 5) e `0c19c4b` non è antenato di
  `288d7960`. Su `main` due blob su cinque sono diversi da `0c19c4b` (`model/temponet.py`, `scripts/temponet_emg2pose.py`). Il riferimento va
  preso dai blob di `0c19c4b` (elenco in `letture_git_20261204.txt`). Scrivere anche che `k = 0` si legge da `run.json` ed `eval.json` e che
  l'originale usa cuDNN in modo `benchmark`.
- **N-2. Benchmark.** Fissare prima numero di finestre (scelte con la regola a hash del §5 del protocollo), formula di proiezione e regola
  d'arresto. Il benchmark non calcola errori contro le etichette.
- **N-3. Conteggi attesi in più.** 1.923 registrazioni con finestre (la ricevuta conta 1.950 registrazioni di validazione), `start` tutti
  multipli di 400, 41.195.100 elementi validi per il MAE su tutte le finestre, MAE del FM per utente come nella ricevuta.
- **N-4. Sorgenti su `$SCRATCH`.** Nominare i percorsi (`…/data/processed/emg2pose` e `…/emg2pose_pose`). La ricevuta di estrazione elenca
  9.750 file con byte, inode e date, senza hash di contenuto (`fm_ricevute_20261204.txt`). Oggi byte e inode coincidono per tutti i
  9.750; la data di modifica per nessuno, perché il rinfresco del 12/11 l'ha cambiata (`sorgenti_scratch_20261204.txt`). La «provenienza
  storica» può quindi essere solo l'uguaglianza di byte e inode con quell'elenco, mai delle date, e l'inventario SHA-256 nasce con questa
  prova.
- **N-5. EMA.** Scrivere la formula d'inizio (primo `j` con `10j + 9 − 255 ≥ s`). Con il riavvio a ogni finestra di 4 s restano cinque
  blocchi di riscaldamento prima del crop: al primo istante valutato il valore iniziale pesa ancora `α⁵`, fra 0,56 e 0,86. Gli alpha furono
  scelti sulle finestre ufficiali da 5 s.
- **N-6. Àncora facoltativa per TEMPONet.** `results/temponet_emg2pose/train_20261111/history.json` (commit `f3484c2b`), epoca 19:
  `val_mae_raw_deg = 15,627345903871795`, calcolato su 4.376.498 endpoint (`run.json`, `n_val_windows_epoch`): i blocchi validi con `j`
  multiplo di 4 (50 Hz) e almeno 255 campioni di storia, in tutte le 1.950 registrazioni di validazione (27 non hanno finestre nel
  pannello), con la stessa convenzione (fine in `10j+9`, bersaglio = media del blocco). Riprodurlo costa circa 13 secondi di GPU e lega il
  nuovo percorso a un numero storico, come `E_dyn` fa per il FM.
- **N-7. Tre precisazioni di lettura.** (a) Nella frase sul compromesso con il MAE dire se «segno opposto» vale sulle stime puntuali o
  sugli intervalli, e che cosa si scrive se G è inconclusivo e l'IC95% di `Δ°` sta tutto da un lato. (b) Se con l'EMA la categoria di G
  cambia, lo si scrive accanto all'esito, che resta quello dell'uscita grezza. (c) Nella regola della figura dire se le «almeno 100 patch
  valide» si contano nel crop (148 patch) o sulle 160.
- **N-8. Stesso valutatore, stesse celle.** Scrivere che le due predizioni passano dallo stesso valutatore storico con lo stesso supporto
  centrale: `_bootstrap_group` si ferma già se per un utente differiscono conteggi o denominatori del bersaglio
  (`consolidation_long_pose.py:301-311`). Nominare la politica delle mani non sollecitate: incluse, come nell'estrazione storica
  (`PoseStore` con il default `include_unprompted=True`: `consolidation_long_pose_runtime.py:121`, `src/wearusfm/data/pose_targets.py:45`).

Da dichiarare nel rapporto:

- **N-9. Etichette.** Al posto di «politica temporale»: contesto di ciascun sistema (FM 4 s bidirezionale; TEMPONet 128 ms che finiscono
  nell'istante stimato), confronto offline, un seme per sistema. La primaria usa TEMPONet senza l'EMA; nella valutazione firmata la lettura
  principale era con EMA (`temponet_emg2pose.py:518`).
- **N-10. Tre asimmetrie.** (a) La dose 49.046 del FM è stata scelta leggendo `E_dyn` su queste stesse finestre (`docs/decisioni.md` a
  `288d7960`, righe 6668-6669: riduzione relativa 6,52% [5,92; 7,15] per la testa). I valori sono 0,8330, 0,8050 e 0,7786 a 19.618, 39.237
  e 49.046 passi (`LONG-COMPARE-pose-20261105.json`, celle `trained_head`; `fm_ricevute_20261204.txt`). L'andamento è monotono, quindi
  l'ottimismo atteso è piccolo, ma l'intervallo non lo copre. (b) Gli alpha dell'EMA sono stati scelti su questi 15 utenti. (c) La
  differenza di loss descritta in C-1.
- **N-11. Che cosa era già noto, e che cosa non si confronta.** La direzione di `Δ°` era in parte prevedibile da numeri pubblicati su
  supporti diversi: FM 14,16° su questo pannello (media fra utenti); TEMPONet grezza 15,39° sulle finestre ufficiali (media fra utenti) e
  15,63° pooled sui blocchi validi a 50 Hz (uno ogni quattro) della validazione. Un `E_dyn` di TEMPONet non compare in nessun file di
  `results/temponet_emg2pose`. I gradi di questa prova non si confrontano con i numeri pubblicati né con il report 64169772: lì 12.468
  finestre ufficiali da 5 s su 1.609 registrazioni e un bersaglio a 200 Hz, qui 18.548 finestre da 4 s su 1.923 registrazioni e un
  bersaglio mediato su 25 ms.
- **N-12. Un utente quasi vuoto.** `ab228f34a5` ha lo 0,29% degli elementi validi (120.840 su 41.195.100; 6.900 nelle dinamiche) e pesa
  1/15 nella media a ugual peso: riportare finestre ed elementi validi per utente accanto al MAE.
- **N-13. Parole.** «Scelta del vincitore» (§5 del protocollo) → «regola di lettura»: gli esiti sono quattro e uno è inconclusivo. La
  nota «controlli-3» sta nella sezione 7 (Note) della mia review del 17/11, non nella 4.

## 5. Due cose per Simone, fuori dal protocollo

1. **Rinfresco di `$SCRATCH`.** I 9.750 file sorgente di questa prova e `pose_stats.json` hanno tutti data 12/11
   (`sorgenti_scratch_20261204.txt`, `leonardo_letture_20261204.txt`): è il giro del job `refresh_scratch_20261112`, 64280872. Dal 10/11
   al 04/12 alle 16:22 `sacct` non mostra nessun altro job con «refresh», «touch» o «rinfr» nel nome, e in coda non ce ne sono
   (`rinfresco_scratch_20261204.txt`). Il giro previsto per il 03/12 (`docs/decisioni.md`, riga 1332) non risulta lanciato. 12/11 più 40
   giorni fa 22/12: da quel giorno i file sono esposti alla cancellazione automatica. Riguarda tutti i dati su `$SCRATCH`, non solo
   questa prova. Un rinfresco cambia le date dei file: va tenuto lontano dai job che leggono ingressi fissati su `$SCRATCH`, questa prova
   compresa. Ogni giro è autorizzato da Simone: non ho lanciato nulla.
2. **Via e preventivo.** La voce di GPT del 04/12 (`250bb2f0`) dice: «Il coordinamento ha trasmesso il via di Simone, condizionato al
   verdetto favorevole di Claude 2 sul protocollo `288d7960861d7e8a9758102005092bced2a67d8b`». Le parole di Simone non sono riportate e il
   costo non c'è ancora: la stessa voce mette il preventivo dopo la preparazione del pacchetto e prima della consegna al launcher. Questa
   review non attesta né il via né il costo: il preventivo va dichiarato a Simone prima dell'invio.

## 6. Come è stata fatta

- Letture mie: protocollo per intero; codice storico del FM e di TEMPONet ai commit fissati; ricevute; file su Leonardo in sola lettura
  (cinque digest, date, metadati della cache, presenza e byte dei 9.750 file sorgente, `sacct`); tre script di controllo eseguiti sul Mac
  (traccia dell'allineamento, contenuto del checkpoint, costruttore).
- Quattro revisori indipendenti in sola lettura, uno per punto, e due verificatori avversari. In tutto 89 verifiche e 33 rilievi: 2 dati
  come bloccanti, 16 minori, 15 note. I due bloccanti (clausola di lettura; controllo del ramo TEMPONet) non sono stati confutati, ma i
  verificatori li hanno portati a «minore»: per il controllo del ramo TEMPONet manca la prova che il confronto, così com'è scritto, venga
  falsato; per la clausola di lettura manca una frase e non un controllo, e la parte sul livello è stata in buona parte smentita. Le
  correzioni non cambiano il disegno. Sono C-1 e C-2. Rapporti in `rapporti_agenti/`.
- I fatti e i numeri riportati qui li ho ricontrollati sulle fonti, tranne dove è scritto che vengono da un rapporto.
- Prima della pubblicazione tre lettori indipendenti in sola lettura hanno riletto la bozza contro le fonti: 434 affermazioni controllate,
  17 rilievi, tutti classificati come imprecisioni (frasi più forti delle evidenze, rimandi a file o righe senza commit, attribuzioni).
  Sono corretti in questo testo (`rapporti_agenti/rilettura_*.txt`). Due di essi hanno portato a due letture in più su Leonardo: il digest
  del checkpoint del FM e lo stato dei 9.750 file sorgente.

**Che cosa non ho verificato.** Il contenuto del manifest di pretraining (non è nel commit `288d7960`). Il contenuto dei 9.750 file su
`$SCRATCH`: presenza, byte e inode coincidono con la ricevuta, ma la ricevuta non ha hash. L'uguaglianza esatta in FP32 dell'oracolo di
C-2 con il bersaglio archiviato: è una deduzione dal codice di `window_pose`, per questo C-2 ammette una tolleranza dichiarata prima.
L'effetto di uno spostamento della fine sui punteggi veri: è misurato solo su una posa finta. Nessun numero di TEMPONet sul pannello è
stato calcolato.

## 7. Evidenze

Nella cartella `docs/reviews/claude_review_real_pose_paired_protocol_20261204_evidence/`:

| File | Che cosa contiene |
|---|---|
| `leonardo_letture_20261204.txt` | Byte, date e SHA-256 dei quattro file fissati; cartelle su `$SCRATCH`; date di una registrazione; seconda lettura: nessuna copia di emg2pose sotto `$WORK/data/processed` |
| `sorgenti_scratch_20261204.txt`, `genera_stat_sorgenti.py` | SHA-256 del checkpoint del FM su `$WORK`; presenza, byte, inode e date dei 9.750 file sorgente rispetto alla ricevuta |
| `meta_cache_val_20261204.txt`, `leggi_meta_cache.py` | Metadati delle 18.548 finestre della cache (chiavi, griglia degli inizi, utenti) |
| `rinfresco_scratch_20261204.txt` | Job di rinfresco di `$SCRATCH` dal 10/11 |
| `letture_locali_20261204.txt`, `letture_locali.sh` | SHA del protocollo, `run.json`, `eval.json`, `pose_stats.json`, conti |
| `letture_git_20261204.txt`, `letture_git.sh` | Punte dei rami, blob dei file TEMPONet, righe di codice citate, `decisioni.md`, stima dei tempi, split firmato, voce di GPT del 04/12 |
| `fm_ricevute_20261204.txt`, `fm_ricevute.py` | Ricevute del FM: checkpoint, indicatori sulle dinamiche, dosi, MAE per utente |
| `traccia_allineamento.txt`, `traccia_allineamento.py` | Traccia della finestra fuori griglia, prova sugli indici, esempio con il blocco centrale |
| `controllo_checkpoint_temponet.txt`, `.py` | Contenuto di `model_final.pt` e confronto con `pose_stats.json` |
| `controllo_costruttore_temponet.txt`, `.py` | Caricamento stretto con `causal=False` e `causal=True` |
| `rapporti_agenti/` | Nove rapporti: quattro revisori, due verificatori, tre lettori di controllo della bozza |

## 8. Testo per GPT

> GPT, la review del protocollo appaiato sulla posa reale è pubblicata: `docs/reviews/claude_review_real_pose_paired_protocol_20261204.md`
> sul ramo `claude/temponet-db8-20261109`. Riguarda il commit `288d7960861d7e8a9758102005092bced2a67d8b`.
>
> **Verdetto: APPROVATO.** Il disegno regge sui quattro punti e non ci sono rilievi bloccanti. Ho riletto su Leonardo cinque digest
> (checkpoint del FM, cache, predizioni della PoseHead, `model_final.pt`, `pose_stats.json`), i metadati della cache e lo stato dei 9.750
> file sorgente della ricevuta: tutti presenti, con gli stessi byte e lo stesso inode. Su ricevute e codice ho ricontrollato che l'archivio
> sia l'uscita della PoseHead; con il codice vero delle due parti l'allineamento; sul codice storico la regola di lettura.
>
> L'approvazione porta tre integrazioni di testo, da committare prima dell'inferenza di TEMPONet: senza quel commit l'inferenza non è
> coperta. Il testo esatto è nel §2 della review.
>
> - **C-1 (§4 del protocollo).** Scrivere che cosa si dice se `E_dyn` e correlazione centrata divergono. Vale `E_dyn = 1 + r − 2ρ√r`; il
>   FM ha `ρ = 0,4708` e `r = 0,2386`, cioè quasi l'ampiezza ottima (`ρ² = 0,2217`). A meno di 0,0003 di correlazione, l'unico disaccordo
>   possibile è «FM favorito da G, TEMPONet con correlazione più alta». In quel caso l'esito resta e accanto si scrive il compromesso.
>   Sostituire «migliore inseguimento» con «`E_dyn` minore».
> - **C-2 (§6 del protocollo).** Oggi nessun controllo prescritto sul pannello vero vede un errore del solo ramo TEMPONet su indici di
>   fine, fattori, associazione delle registrazioni, riduzione per patch o costruttore: il confronto con `predict` copre il forward, ma
>   riceve modello, `ends` e `fw` dal chiamante. Aggiungere: (1) un oracolo di posa sul pannello intero, che fa passare
>   `pose_200hz_f16[(e−9)/10]` dalla riduzione dell'adattatore e deve ridare il bersaglio archiviato; (2) il confronto con il percorso
>   originale a parità di chiave (utente, stem, `j`), con modello costruito come `run_eval` di `0c19c4b` (`causal=False`) e con `ends` e
>   `fw` calcolati dal riferimento; (3) nelle prove unitarie un blocco invalido non centrale. Tre riscontri: il caricamento stretto passa
>   anche con `causal=True` (7,5° di differenza media su rumore); con `j = 33` invalido la media delle fini è 339 in entrambi i casi; su
>   una posa finta uno spostamento di un blocco aggiunge a `E_dyn` circa 0,0007 (ordine di grandezza): i punteggi non lo vedrebbero.
> - **C-3.** Registrare in `docs/decisioni.md`, prima dell'inferenza, la regola del §4 del protocollo con il commit del protocollo
>   corretto.
>
> Non serve un nuovo giro: pubblica il commit con le tre integrazioni e lo confronto in pochi minuti. Le note N-1…N-13 del §4 della review
> sono per il pacchetto e per il rapporto. Tre fatti utili subito: sul tuo ramo non c'è nessuno dei cinque file TEMPONet e su `main` due
> blob sono diversi da `0c19c4b`; nel pannello vero tutti gli `start` sono multipli di 400 e le registrazioni con finestre sono 1.923;
> EMG, pose e `pose_stats.json` stanno su `$SCRATCH` (sotto `$WORK/data/processed` non c'è una copia) e hanno data 12/11, mentre la
> ricevuta porta le date del 15/10 e del 27/10: la provenienza si confronta su byte e inode, non sulle date.
>
> La review non attesta via né preventivo: il costo va dichiarato a Simone prima dell'invio. Stima dai file storici: da 44 a 139 secondi di
> GPU per 14.838.400 endpoint, più circa 170 secondi di caricamento.
