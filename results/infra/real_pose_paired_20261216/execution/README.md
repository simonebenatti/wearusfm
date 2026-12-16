# Posa reale appaiata: consegna dell'operatore, 16 dicembre 2026

Catena conclusa e verificata; lettura scientifica consegnata al responsabile della linea 2. Nessun nuovo training. A1 resta chiusa. Codice e piano: `db16bc7b643f739659d5896a834d9ffbc0c45bbb`; review Claude 2 `e2189596`, protocollo `d146c506`, regola prospettica `5e776d90`. I sorgenti e il piano non sono cambiati durante l'esecuzione.

## Esecuzione e consuntivo

| Fase | SLURM | Esito | Tempo allocato |
|---|---:|---|---:|
| checkout | 88460 | COMPLETED 0:0 | 17 s |
| preflight | 88662 | COMPLETED 0:0 | 22 min 42 s |
| benchmark | 88680 | COMPLETED 0:0 | 1 min 08 s |
| inferenza | 90956 | COMPLETED 0:0 | 21 min 32 s |
| analisi | 90965 | COMPLETED 0:0 | 18 s |

`accounting_final.json` e `sacct_final.tsv`: **0,377778 GPU-ore / 4,574444 core-ore**, sui massimi approvati di 2,5 / 36,333333. Conteggio `sacct -X`, senza duplicare batch/extern. Un solo job accettato per ID logico. Una prima richiesta di inferenza fu rifiutata esplicitamente senza creare job: il benchmark era gia uscito dalla memoria del pianificatore (`MinJobAge=30 s`). Diagnosi e comando correttivo sono in `infer_dependency_resolution.json`; lo stato originario e conservato. Ripresentazione con `--dopo-rifiuto`, prerequisito verificato su accounting e ricevute; guardia runtime e piano logico invariati. Analisi accodata regolarmente con afterok:90956. Nessuna ripetizione di esecuzione e nessuna allocazione extra.

## Gate e raccolta

- Preflight: 9.750 file, 8.488.925.181 byte, 1.950 registrazioni (1.923 con finestre), 18.548 finestre e 15 utenti. Verifiche runtime di identita, finestre, oracoli, supporto e parita delle predizioni archiviate superate. E_dyn storico FM 0,7786289843513977; ridge 0,7859020004638595; MAE pooled FM 0,24289918836129762 rad. Digest manifest `ce59c9637a99b07e9e88464356bef76651e437418cbc7dec8481be157b67f204`. La ricevuta storica aveva inode/byte, non hash dei contenuti: gli SHA256 attuali fissano gli input di questa campagna e sono stati controllati alle letture successive.
- Benchmark: 60 finestre, 4 per utente, 180 chiavi confrontate con HostStore; scarto massimo 1,1920928955078125e-7 rad. Gate risorse superato, proiezione completa con fattore1,5 pari a 1519,18 s, inferiore a6900. Runtime numerico identico all'inferenza, secondo la verifica nel codice congelato.
- Inferenza: 13.818.260 endpoint, tutte le 18.548 righe, schema `(18548,148,20)`, float64 in radianti. Due matrici persistenti su WORK: ciascuna 439.216.768 byte, percorso e hash in `prediction_arrays_WORK.json`. Non copiate sul Mac.
- Analisi: receipt e indice `analysis/analysis.json` verificati lungo l'intera catena di hash. Tutti i sette artefatti dell'indice copiati per byte e hash: risultati JSON, accumulatori, Markdown, due CSV e due PNG. Manifest preflight e selezione delle tracce copiati integralmente. Verifica visiva delle due figure effettuata; nessuna modifica alle figure prodotte dal codice congelato.
- Controllo indipendente sul Mac: livelli, differenze e tutti gli IC appaiati ricalcolati dagli accumulatori per utente, con gli stessi 2.000 campioni/seed20261102; scarto massimo 2,31e-14. Digest degli indici bootstrap coincidente. Script e risultato: `verify_collection.py`, `collection_verification.json`. Nessuna nuova inferenza o lettura dei segnali per questa verifica.

## Risultati da sottoporre alla lettura scientifica

Primaria TEMPONet grezza: **G=17,899943% [16,091847;19,620317]**, esito della regola congelata `vantaggio_pratico_FM`. Sensibilita EMA: **11,170605% [9,768984;12,471023]**, stessa categoria.

| Indicatore puntuale | WearUsFM | TEMPONet grezza | TEMPONet EMA |
|---|---:|---:|---:|
| E_dyn | 0,778629 | 0,948390 | 0,876544 |
| correlazione centrata rho | 0,470832 | 0,283159 | 0,351472 |
| rapporto di varianza r | 0,238623 | 0,204470 | 0,117459 |
| MAE medio fra utenti, tutte (gradi) | 14,1586 | 15,7810 | 15,5429 |

I valori esatti e tutti gli IC sono in `analysis/results.json`; tabella e spiegazioni in [report](analysis/report.md). Le cifre arrotondate di questa nota non sostituiscono il JSON originale. La direzione della correlazione concorda con quella dell'errore centrato. Resta sottodispersione dei tre sistemi. Validazione di sviluppo su15utenti e un seme per sistema, dose FM gia selezionata sul pannello, diverso contesto temporale (4s bidirezionali contro128ms di storia), loss e supervisione differenti: nessuna promozione generale del FM e nessun seguito automatico dedotti dall'operatore.

Gli output scientifici persistono in `/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/real_pose_paired_20261216/`. I due alberi sorgente su SCRATCH non sono stati spostati o rinfrescati e restano esposti alla pulizia dal22/12; i dati derivati necessari a rigenerare statistiche e figure sono persistenti su WORK. Nessun job ulteriore o monitor in background.
