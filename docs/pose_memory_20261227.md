# Linea 2 · Memoria fra finestre EMG con il 30M congelato

27 dicembre 2026. Simone ha chiesto «preparalo e lancialo». Esperimento esplorativo offline, indipendente da P4, DELTA e SPATIAL. Il solo operatore degli invii è 2-TCN head launcher. Nessun aggiornamento del FM, nessun accesso al test ufficiale. Nessuna posa iniziale o calibrazione personale. Le annotazioni di train supervisionano i lettori. Le annotazioni val servono esclusivamente per verificare e misurare.

## Domanda e dati

Può lo stato ricorrente della finestra precedente ridurre l'errore di postura assoluta di un nuovo utente? Usiamo il teacher T100-G 30M al passo 49.046 della consolidazione del 05/11, SHA-256 `bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490`. Le due cache congelate su WORK sono verificate per SHA, configurazione, utenti, tempi e supporto in [data.py](../scripts/pose_memory/data.py). Nessuna nuova estrazione. Finestre di 4 s a 2 kHz con 160 patch da 25 ms. Per ogni finestra usiamo i latenti post-backbone mediati sui 64 slot, con otto medie successive di 500 ms. Normalizzazione per componente calcolata sui soli ingressi di train. Il predittore non riceve identità, pose precedenti, etichette, né indicazioni di validità degli angoli.

Ordinare le finestre all'interno di utente, lato, sessione e registrazione. Richiedere esattamente 8.000 campioni tra inizi successivi. Rifiutare duplicati e sovrapposizioni. Ogni buco o cambio di registrazione azzera lo stato. Conservare nel flusso anche le finestre prive di etichette. Il contesto cresce sino a 10 finestre. Nessuna finestra futura. La stima utilizza tutti i 4 s correnti, quindi non misura la latenza in streaming.

| Insieme | Utenti | Finestre | Transizioni contigue | Utenti con storia |
|---|---:|---:|---:|---:|
| Train | 40 | 1.907 | 528 | 30 |
| Validazione mista User e User-Stage | 15 | 18.548 | 3.908 | 15 |

Numeri geometrici prima delle maschere, verificati sui metadati. Le transizioni val coprono 445 registrazioni, 17 attività su 29. Circa il 48% delle finestre con storia è unconstrained, contro il 23% dell'intero pannello. Riferire sempre la copertura effettiva. Il risultato primario generalizza solo al sottoinsieme studiato. Pannello di sviluppo già osservato in P1–P2.

## Lettori, controlli e regola fissata prima del calcolo

La GRU unidirezionale 384 → 32 usa l'ultimo stato della finestra per stimare 20 correzioni additive in gradi, lineare inizializzata a zero e scala fissa 10°. Le predizioni della testa nativa rimangono il punto di partenza. Ogni correzione è costante nella finestra. Per costruzione preserva la dinamica centrata interna, ma può causare salti fra finestre. Nessuna ottimizzazione su val.

- Due fit da identiche inizializzazioni, stesse sequenze e stessa esposizione. **memory** mantiene lo stato tra finestre contigue. **reset** è addestrata azzerandolo ogni 4 s. **off** applica lo stesso azzeramento solo in inferenza ai pesi di memory. **native** lascia invariata la testa storica.
- Seme 20261227, AdamW a 0,001, decadimento pesi 0,01, clipping a norma 1, 24 epoche senza selezione, batch di 32 segmenti mescolati. MAE sui 20 giunti, sui soli istanti validi del crop [6,154), poi media sulle finestre valide del batch. Retropropagazione sull'intero segmento, padding finale escluso. Seme singolo, 40.788 parametri per lettore.
- Primario Δ = MAE memory − MAE reset sulle finestre con predecessore contiguo, per utente sui medesimi punti e poi media tra utenti. IC95% percentile, 10.000 ricampionamenti appaiati degli utenti ordinati, PCG64 seme 20261221. Se il supporto effettivo non include tutti i 15 utenti, solo descrittivo.
- Segnale favorevole se Δ ≤ −0,30° e limite superiore <0, con limite superiore del delta contro native e contro off entrambi <0. Altrimenti distinguere il solo vantaggio vs reset dai casi inconclusivi. Peggioramento se Δ ≥ +0,30° con limite inferiore >0. Gli IC sono marginali, nessuna promozione automatica. Pubblicare anche tutto il pannello e l'errore assoluto sui cambi di angolo dalla patch 153 alla 6 della finestra seguente quando entrambe valide (325 ms tra centri, esclusi i bordi). Non sommare livelli e dinamica.
- Richiedere identità tra memory e off sugli inizi di segmento entro la tolleranza numerica, e la parità native sul pannello completo con 14,1586279° e 41.195.100 angoli. Un esito nullo delimita questo lettore su queste sequenze.

## Esecuzione e consuntivo

[Piano](../results/infra/pose_memory_20261227/plan.json). IscrB_WearUsFM, coda seriale, 0 GPU. Checkout 4 CPU, 2 GiB e 5 min. Analisi 2 CPU, 16 GiB e 50 min. Tetto totale 2 ore CPU, 2,30 con 3 min extra per ciascun job. Sul Mac una simulazione sintetica alla stessa numerosità ha richiesto circa 11 s per fit e inferenza, escluse lettura, decompressione, metriche e avvio. Il file maggiore decompresso è lat val di 2,12 GiB. La lettura procede per profondità singola. Riservare 0,25 GiB su WORK oltre ai fabbisogni concorrenti e 40 GiB di margine.

1. Prima del deploy, review indipendente del critico e commit di rilascio, SHA verificato su origin e nel solo riferimento deploy/pose_memory_20261227 di Leonardo. Verificare assenza di destinazioni, scambi, ID e conflitti, quote e saldo. Cache in sola lettura.
2. Dal worktree congelato preparare separatamente i due comandi con `python3 scripts/pose_memory/launch.py checkout SHA` e `python3 scripts/pose_memory/launch.py analysis SHA`. Il launcher chiama il preparatore canonico del Mac. Passare cmd e workdir direttamente allo strumento. Dopo checkout sottomesso, rileggere ledger e stato locale dell'analisi e inviare subito con afterok.
3. Nessun retry cieco. Risposta ambigua da riconciliare col submitter. In caso di solo rifiuto della dipendenza scaduta attendere COMPLETED 0:0 e log di checkout pronto, rigenerare e sostituire solo la coppia --dopo ID con --dopo-rifiuto, confrontando gli argomenti. Stop su altri errori. Se checkout fallisce ritirare l'eventuale analisi dipendente.
4. Esigere entrambi COMPLETED 0:0. Raccogliere solo receipt.json, audit.json, fits.json e report.json per nome. Verificare digest dei pesi su WORK, job dal ledger, ricevuta dal log MEMORY_COMPLETE e ripetere sul Mac `python3 -m scripts.pose_memory.verify CARTELLA SHA JOB_ID SHA_RICEVUTA`. Verificare i consumi e pubblicare risultati, decisioni e registro nelle due sezioni, senza pesi o segnali.
