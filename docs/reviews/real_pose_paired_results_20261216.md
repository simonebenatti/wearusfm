# Posa reale su emg2pose · Lettura scientifica del 16 dicembre 2026

**WearUsFM 30M ha un vantaggio pratico stimato nella ricostruzione offline sui 15 utenti di sviluppo.** Riduce sia l’errore sulle variazioni della posa sia quello sugli angoli assoluti. Rimane una forte attenuazione del movimento.

Il [protocollo](../real_pose_paired_protocol_20261202.md) a `d146c506` e la regola a `5e776d90` precedono l’inferenza. I risultati dell’operatore sono a `9d5fa4c05acde0c84c82c9b57b1ed84f04f5ad3c`. Il [rapporto completo](../../results/infra/real_pose_paired_20261216/execution/analysis/report.md) riporta i livelli, tutti gli intervalli e le differenze appaiate.

## Confronto prespecificato

Stessi 20 angoli e istanti validi nelle stesse finestre di 4 s. Su 18.548 finestre di 1.923 registrazioni, 16.647 hanno almeno un elemento per il MAE. Delle 8.329 dinamiche, 8.327 consentono la misura centrata nel ritaglio comune. Per ogni giunto e finestra si sottrae la media temporale separatamente da stima e bersaglio. Un errore dinamico normalizzato pari a 1 corrisponde a predire una posa costante. Il MAE in gradi mantiene la postura assoluta e dà lo stesso peso a ciascun utente.

| Misura | WearUsFM 30M | TEMPONet grezza | TEMPONet con EMA |
|---|---:|---:|---:|
| Errore dinamico normalizzato | 0,7786 | 0,9484 | 0,8765 |
| Correlazione centrata ρ | 0,4708 | 0,2832 | 0,3515 |
| Varianza predetta / reale r | 0,2386 | 0,2045 | 0,1175 |
| MAE su tutte le finestre valide | 14,16° | 15,78° | 15,54° |
| MAE sulle dinamiche | 15,84° | 17,93° | 17,63° |

Il contrasto primario con TEMPONet grezza dà **G = 17,90% [16,09%, 19,62%]** di riduzione relativa di E_dyn. La stima supera il 2% e il limite inferiore dell’IC95% è positivo. L’EMA per giunto già fissata riduce il distacco a **11,17% [9,77%, 12,47%]**, stessa categoria. Il vantaggio in gradi su tutte le finestre è rispettivamente 1,62° [1,31°, 1,93°] e 1,38° [1,08°, 1,70°]. Le differenze di correlazione FM meno TEMPONet sono +0,188 [0,172, 0,202] e +0,119 [0,104, 0,133]. Le direzioni concordano.

## Che cosa spiega il distacco

La centratura rimuove il vantaggio che si otterrebbe indovinando soltanto la postura media. Rispetto a una stima costante, l’errore quadratico sulla variazione scende del 22,14% per il FM, del 5,16% per TEMPONet grezza e del 12,35% con EMA. Queste percentuali usano un denominatore diverso da G.

Vale E_dyn = 1 − ρ² + (√r − ρ)². Tra TEMPONet filtrata e FM la differenza di errore è 0,09792. Il termine di correlazione contribuisce per 0,09815 e quello di ampiezza per −0,00024. Il FM segue meglio la forma del movimento su questo pannello, ma la deviazione standard delle oscillazioni predette è appena il 48,85% di quella reale, calcolata sui dati centrati e standardizzati. A correlazione invariata, la migliore riscalatura globale positiva abbasserebbe E_dyn di appena 0,00031. Amplificare tutte le oscillazioni aumenterebbe anche gli errori.

Nelle [tre finestre scelte prima dell’inferenza](../../results/infra/real_pose_paired_20261216/execution/analysis/trace.png), entrambe le reti mancano gran parte della caduta iniziale nella prima e sottostimano gli angoli alti nella seconda. Nella terza entrambe seguono la salita attorno a 2 s. Questi esempi illustrano perché il vantaggio medio coesiste con errori locali grandi.

**Controllo descrittivo per utente, senza un secondo verdetto.** Dagli [accumulatori](../../results/infra/real_pose_paired_20261216/execution/analysis/accumulators.json) e dalla [tabella individuale](../../results/infra/real_pose_paired_20261216/execution/analysis/per_user.csv), E_dyn e MAE risultano inferiori per il FM in tutti i 15 utenti rispetto a entrambe le uscite. Nessun E_dyn aggregato raggiunge 1. Individualmente la grezza supera 1 per `2af4aec870` (1,012) e `ab228f34a5` (1,094), l’EMA solo per quest’ultimo (1,004), il FM mai. L’ultimo utente ha appena 7 finestre dinamiche valide. I 15 confronti hanno precisione diversa.

## Verifica e portata

Verificati i 46 file del manifest contro i blob pubblicati, la catena delle quattro ricevute con i rispettivi risultati e il riferimento storico della PoseHead a `2930d7d6`. Ricalcolati livelli e contrasti dagli accumulatori per utente con le molteplicità dei 2.000 campioni appaiati, seme 20261102. Digest degli indici `e22f0e59a61db86368251496547f7c4708f3be55545773a3156fe5980f68021e` identico, punti e limiti degli intervalli riprodotti entro 2 × 10⁻¹¹. La rilettura usa i dati pubblicati senza rieseguire l’inferenza. Cinque allocazioni concluse, 0,37778 GPU-ore e 4,57444 core-ore secondo il [consuntivo](../../results/infra/real_pose_paired_20261216/execution/sacct_final.tsv).

Gli utenti erano esclusi dal training ma già usati per scegliere la dose del teacher T100-G (49.046 passi) e gli α dell’EMA. C’è un seme per sistema. Il teacher usa 4 s bidirezionali e la PoseHead allenata con MSE. TEMPONet indipendente, epoca 19, usa 128 ms di storia per blocco e L1. Il filtro prolunga la memoria del passato. Il confronto quantifica i sistemi completi in condizioni offline. Rimangono aperti il contributo specifico del pretraining, la resa a pari contesto e la generalizzazione al test ufficiale. A1 resta chiusa. Nessun seguito automatico.
