# Dove WearUsFM perde il movimento

**Linea 2 · 16 dicembre 2026 · analisi descrittiva su emg2pose, validazione di sviluppo.** Il limite più evidente è la compressione delle escursioni. Si aggiungono errori temporali variabili, oscillazioni durante la quiete e un livello di posa spesso errato. Gli estremi della finestra non concentrano la maggior parte degli errori osservati. Le misure si sovrappongono e non permettono di assegnare quote causali al backbone o alla testa.

[Protocollo fissato prima degli eventi](../../../docs/trajectory_pose_protocol_20261216.md) a `e3fec1c1` · [Parità dei dati](audit.json) · [Stime con intervalli e differenze appaiate](estimates.tsv) · [Tabella per utente e giunto](breakdown.tsv) · [Confronto globale precedente](../real_pose_paired_20261216/execution/analysis/report.md).

## 1. Stesse sequenze e stessa unità

Rilettura in locale delle uscite esistenti del teacher WearUsFM T100-G 30M a 49.046 passi e di TEMPONet L1 all’epoca 19, grezza e filtrata con la media esponenziale (EMA) già fissata. Sono 15 utenti tenuti fuori dai rispettivi training, ma usati durante lo sviluppo. Un seme per sistema. Il teacher osserva 4 s bidirezionali. TEMPONet usa 128 ms di storia per blocco, l’EMA porta memoria dei blocchi precedenti. Il confronto interessa i sistemi completi in ricostruzione offline.

Tutti e quattro i digest di input coincidono. Accertati ordine e identità di utenti, registrazioni, finestre, 20 giunti, maschere, istanti e unità. Riconversione del teacher e dei bersagli con le statistiche train. Controllo delle matrici centrali contro gli hash del preflight e dei momenti per utente contro gli accumulatori storici. Il ritaglio comune [6,154) riproduce le seguenti misure entro 10⁻¹⁰.

| Indicatore storico | WearUsFM | TEMPONet | TEMPONet EMA |
|---|---:|---:|---:|
| MAE macro fra utenti | 14,159° | 15,781° | 15,543° |
| E_dyn sulle dinamiche | 0,778629 | 0,948390 | 0,876544 |

Le 18.548 finestre delle 1.923 registrazioni con finestre sono tutte disgiunte all’interno di ogni registrazione (distanza minima 8.000 campioni a 2 kHz). Sul ritaglio, 16.647 finestre hanno almeno un bersaglio valido. Il teacher ha 160 patch totali e aggiunge 83.117 istanti validi nelle sei iniziali e 83.716 nelle sei finali ai 2.059.755 del ritaglio. TEMPONet è disponibile solo sulle 148 patch centrali. Nessun riempimento dei buchi.

Per questa diagnosi si usano tutte le finestre ammesse e criteri locali per il singolo giunto. I rapporti usano somme sulle unità eleggibili. Gli IC95% ricampionano **utenti**, 2.000 estrazioni appaiate con seme 20261102. Le numerose misure per dito non aumentano la numerosità indipendente a centinaia di migliaia. Le stime sono condizionate a pannello, selezione e checkpoint.

## 2. Quanto si muovono le predizioni

Nei 547.666 blocchi giunto × 900 ms con almeno 10° reali e supporto completo si considerano gli istanti di massimo e minimo del riferimento. La differenza fra i due angoli predetti a quegli istanti mantiene il segno. L’escursione libera cerca invece i due estremi della previsione ovunque nel blocco, anche in ordine invertito. È una lettura generosa che accredita anche rumore e oscillazioni estranee.

![Escursione reale, massima prevista e sincrona](escursione.png)

| Blocchi | N | Reale | FM agli istanti veri | FM libera | Quota libera, IC95% |
|---|---:|---:|---:|---:|---:|
| Tutti | 547.666 | 32,68° | 7,81° | 16,85° | 51,58% [49,07–54,23] |
| Rapidi | 291.180 | 46,72° | 12,31° | 22,42° | 47,99% [45,52–50,62] |
| Lenti | 256.486 | 16,74° | 2,69° | 10,53° | 62,94% [60,16–66,03] |

I rapidi hanno almeno un tratto di 15° in 100 ms. Hanno anche escursioni reali maggiori, quindi il confronto non separa velocità e ampiezza. La frazione sincrona è maggiore nei rapidi (26,36% contro 16,09%). Quella libera è minore. Con soglie di ammissione di 5° e 15° al posto di 10°, la quota libera aggregata del FM è rispettivamente 54,54% e 49,59%.

| Sistema | Escursione sincrona / reale | Libera / reale | Bias ai massimi veri | Bias ai minimi veri | Bias medio firmato |
|---|---:|---:|---:|---:|---:|
| FM | 23,89% | 51,58% | −12,56° | +12,31° | +0,34° |
| TEMPONet | 13,66% | 68,71% | −17,70° | +10,51° | −3,17° |
| TEMPONet EMA | 12,35% | 40,76% | −17,82° | +10,82° | −3,17° |

Il FM ha estremi compressi in entrambi i versi. Gli IC dei bias ai massimi e minimi sono [−14,42°, −10,71°] e [+11,00°, +13,86°]. Il bias medio vicino a zero consente errori di livello grandi e opposti. Anche potendo spostare liberamente gli estremi **entro il blocco**, il FM resta corto di 15,83° in media. La differenza fra le due letture non misura da sola il ritardo. TEMPONet grezza si muove di più, ma meno in accordo con gli estremi veri e con oscillazioni più grandi in quiete.

La quota libera del FM resta sotto il 100% in tutti e 15 gli utenti (26,8–63,5%). Il numero di avvii interni per utente va da 239 a 47.526. Il soggetto meno rappresentato contribuisce soltanto sette finestre dinamiche al pannello storico. Fra i giunti, alla base del medio la flesso-estensione raggiunge liberamente 27,36° su 39,06° (70,04%), il movimento laterale 2,79° su 16,61° (16,82%). Per quest’ultimo si abbinano solo 2 avvii su 20.814, con 11 avvii stimati interni. I tempi individuali in casi così rari non sono interpretabili con precisione. La soglia comune in gradi interagisce con differenze anatomiche di escursione.

### Tempo dei picchi

Su 162.060 massimi e 160.886 minimi reali locali idonei, la ricerca richiede un estremo previsto entro ±200 ms, interno all’intervallo e con rilievo di almeno 2° sui due lati. Le ultime due colonne includono soltanto i rilevati. Un segno positivo indica ritardo.

| Sistema | Massimi / minimi rilevati | Scarto medio max / min | Scarto assoluto medio max / min |
|---|---:|---:|---:|
| FM | 60,46% / 60,72% | +2,4 / +3,6 ms | 66,3 / 63,6 ms |
| TEMPONet | 62,14% / 59,18% | −18,7 / −18,6 ms | 81,1 / 76,0 ms |
| TEMPONet EMA | 39,21% / 36,82% | −0,2 / +8,0 ms | 61,5 / 57,7 ms |

La posizione media è vicina a quella reale per il FM, con molta dispersione e circa quattro estremi su dieci privi di corrispondenza. Il minore scarto assoluto dell’EMA va letto insieme alla sua copertura minore. Le medie possono essere inferiori a 25 ms anche se ogni osservazione è quantizzata a 25 ms.

## 3. Avvii cinematici

Ogni evento riguarda un solo giunto. Si richiede una transizione da una fascia di quiete di 2° per 100 ms a due spostamenti consecutivi nella stessa direzione di almeno 2,5° in 50 ms, con almeno 5° raggiunti in 150 ms. Corrispondenza uno a uno nello stesso verso entro ±250 ms. Si osservano angoli, senza dati che datino la contrazione muscolare.

| Avvii interni, ricerca completa | FM | TEMPONet | TEMPONet EMA |
|---|---:|---:|---:|
| Veri abbinati su 499.202 | 46.004 | 48.527 | 78.899 |
| Abbinati / veri | 9,22% | 9,72% | 15,81% |
| Veri senza coppia | 90,78% | 90,28% | 84,19% |
| Stimati senza coppia / stimati | 83.871 / 129.805 | 148.727 / 197.225 | 207.147 / 286.095 |
| Quota stimati senza coppia | 64,61% | 75,41% | 72,40% |
| Anticipo >25 ms / entro ±25 ms / ritardo >25 ms | 30,08 / 36,74 / 33,19% | 46,57 / 23,47 / 29,96% | 33,38 / 27,68 / 38,94% |
| Scarto medio firmato degli abbinati | +3,4 ms | −17,9 ms | +6,7 ms |
| Scarto assoluto medio degli abbinati | 76,9 ms | 103,9 ms | 96,0 ms |

Il FM ha IC95% [8,51%, 10,08%] sugli abbinati, [63,36%, 65,78%] sugli stimati senza coppia, [−0,26, +7,73] ms sul ritardo medio e [75,11, 79,06] ms sullo scarto assoluto. L’EMA di TEMPONet riconosce più avvii secondo il criterio ma ha più falsi in percentuale e in numero. La zona si definisce sul tempo vero per il richiamo e sul tempo stimato per i falsi, quindi una coppia a cavallo di due zone conta in zone diverse. Gli scarti temporali si riferiscono a insiemi abbinati diversi per ciascun modello.

**Il 90,78% senza coppia non è la percentuale di gesti ignorati.** Lo stesso dito può produrre più transizioni per gesto. Se la stima oscilla già prima della partenza o resta sotto soglia, il rilevatore può mancare una variazione visibile. Esempi scelti secondo hash, uno per categoria. Nel primo il FM inizia 100 ms dopo il riferimento. Nel secondo la stima si muove già, con un grande errore di livello. Nel terzo parte mentre il riferimento è quasi fermo. Nessuna delle tre tracce stima la frequenza dei casi.

![Esempi su avvii del singolo giunto](traiettorie.png)

### Robustezza del conteggio

| Regola FM | Abbinati / veri | Stimati senza coppia / stimati |
|---|---:|---:|
| Principale | 9,22% | 64,61% |
| Spostamento 1,5° su entrambi | 17,94% | 59,12% |
| Spostamento 3,5° su entrambi | 5,66% | 68,98% |
| Spostamento 1,5° solo sulla stima | 20,27% | 71,18% |
| Abbinamento ±125 ms | 7,47% | 71,29% |

Cambiare entrambe le soglie cambia anche il denominatore. A verità fissa, la soglia più bassa sulla stima abbina 101.191 avvii, ma i falsi salgono a 249.448. Cambiano anche la condizione di escursione e quali candidati sopravvivono ai 250 ms fra due partenze. Sono sensibilità descrittive. Non abbiamo scelto una soglia dai risultati.

### Bordi, inizio e lacune

Sul ritaglio comune, 47.560 ingressi giunto × finestra sui 269.440 osservabili (17,65%) mostrano moto già all’inizio. Dopo una lacuna o un tratto iniziale invalido sono 45.424 su 176.960 (25,67%). L’inizio non osservabile non conta come avvio perso. Sul ritaglio, tutti gli 86.366 avvii veri prossimi al bordo hanno ricerca troncata (7,64% abbinati), come altri 57.384 interni vicini a un limite di validità (8,20%).

Su 160 patch del solo FM il 17,50% degli ingressi osservabili è già in moto. Nei 42.092 avvii al bordo con ricerca completa, 9,22% di corrispondenze [8,45%, 10,13%] contro 9,21% [8,51%, 10,07%] su 507.705 interni. Con ricerca parziale al bordo il valore scende a 7,43% su 100.296. I bordi con ricerca completa rappresentano una fascia limitata delle prime e ultime 20 patch.

Il MAE per elemento valido del FM è 14,47° nelle prime sei patch, 14,05° nelle 14 successive, 13,90° nelle 120 centrali, 13,94° nelle penultime 14 e 13,96° nelle ultime sei. Questo MAE pesa gli elementi e differisce dalla media storica fra utenti. Non esiste un solo istante appaiabile fra due finestre sovrapposte. Un effetto di contesto a parità di movimento resta indeterminato.

## 4. Stabilità e postura

Blocchi di 250 ms per giunto. RMS delle oscillazioni rispetto alla media del blocco. L’ultima misura usa l’errore assoluto del livello medio di ciascun blocco.

| Tratto | N | Vero RMS | FM RMS | TEMPONet RMS | EMA RMS | Errore di livello FM |
|---|---:|---:|---:|---:|---:|---:|
| Quiete, escursione ≤2° | 1.186.556 | 0,33° | 1,52° | 3,40° | 1,63° | 12,51° |
| Moto, escursione ≥10° | 1.023.060 | 10,92° | 5,69° | 6,69° | 3,64° | 14,90° |

Il FM oscilla troppo in quiete e troppo poco nel movimento. La fluttuazione RMS dell’errore centrato è 1,55° e 9,24° rispettivamente. Sulle differenze prime centrate dell’errore in quiete si misurano 1,24° per passo nel FM, 2,51° in TEMPONet e 0,67° con EMA. La quiete cinematica può includere incertezza della posa. Il recupero della postura assoluta rimane un problema separato dall’attenuazione.

## 5. Decisione da preparare

Darei priorità alla rappresentazione della variazione locale, mantenendo sotto controllo la stabilità. Una semplice traslazione temporale è poco promettente. I ritardi hanno entrambi i segni e il deficit di ampiezza rimane anche agli estremi liberi. Il confronto globale precedente mostra che amplificare indiscriminatamente peggiorerebbe l’errore.

Come singola **prova futura** confronterei il backbone attuale con una versione che porta alla sua uscita anche le differenze fra patch consecutive del Perceiver, tramite un breve ramo convoluzionale e una proiezione residua inizializzata a zero. Stessa testa, dati, budget di aggiornamenti e loss, con verifica di parità all’inizio. Misurerei se calano E_dyn e l’errore ai veri estremi senza aumentare instabilità in quiete, falsi avvii ed errore di postura. Un aumento della sola escursione libera sarebbe insufficiente. La diagnostica non localizza il difetto in uno strato. Nessun intervento è stato avviato.

## Riproduzione

Il codice è in [scripts/trajectory_pose](../../../scripts/trajectory_pose/). Il file `audit.json` riporta digest, geometrie e versioni. Gli ingressi locali temporanei da WORK sono `consolidation_long_20261105/49046/pose/val/val.npz` e `real_pose_paired_20261216/inference/{raw_rad,ema_rad}.npy` sotto `$WORK/wearusfm_runs/results`. Il quarto file è la copia locale già disponibile di pose_stats.json del train. Le matrici rimangono su WORK. Le copie temporanee sul Mac sono state rimosse dopo la verifica. Nessun accesso al test, job o cambiamento dello storage condiviso.

Dalla radice del worktree, con Python dell’ambiente wearusfm-tok e con INPUT, STATS, OUT e TMP impostati per una riproduzione locale:

```bash
python -m scripts.trajectory_pose.collect "$INPUT" "$STATS" "$OUT" "$TMP/traces.npz"
python -m scripts.trajectory_pose.summarize "$OUT"
python -m scripts.trajectory_pose.figures "$OUT" "$TMP/traces.npz"
PYTHONPATH=src:scripts python -m pytest -q -p no:cacheprovider tests/cpu/test_trajectory_pose*.py tests/cpu/test_real_pose*.py
```

[Esiti delle verifiche](verification.json). Due esecuzioni locali hanno restituito nove artefatti uguali byte per byte, grafici compresi. È stato poi esplicitato NA nel campo delle repliche per le sole righe di conteggio. Verificata l’identità di tutti gli altri byte. 81 test superati. `events.json`, `peaks.json` e `context.json` conservano le somme per utente. `traces.json` identifica le tre selezioni. In `estimates.tsv` la colonna `undefined_draws` conta le repliche senza denominatore. Se sono presenti l’intervallo resta vuoto, come per i ritardi del movimento laterale del medio (236 repliche prive di coppie FM). I campi `minus_fm_` danno la differenza appaiata modello meno FM. La categoria `pairs` è senza osservazioni. Nessun verdetto confermativo, ottimizzazione o seguito automatico.
