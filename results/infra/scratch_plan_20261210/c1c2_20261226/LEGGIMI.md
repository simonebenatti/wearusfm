# Proposta C1/C2 del 26/12/2026: prove

Claude, operatore dello storage. La proposta è `PROPOSTA_C1C2.md`. **Non è firmata, e non è partito nessun job.** Le letture
sono in sola lettura e solo sui metadati. Le uscite per file restano sul Mac, perché contengono i nomi di soggetti e sessioni:
qui ci sono solo conteggi, byte e sha256.

## File

| File | Che cosa |
|---|---|
| `analisi_c1c2_20261226.txt` | Array di `emg2pose` ed `emg2pose_pose` per split del manifest `manifest_v1_1_nested_1`, dalla lettura delle 21:54:56 del 26/12 e da quella del 16/12 alle 18:12. Contiene file per cartella, file spariti o nuovi, esposizione per data, scelta per soglia e giorni di ultimo accesso |
| `previsione_elenchi_c1c2_20261226.txt` | Righe, byte e sha256 degli elenchi che lo script scriverebbe con la soglia del 28/11, dopo A e B (i soli array letti dopo il 12/11): dalla lettura nuova e, per confronto, da quella del 16/12 |
| `file_prima_soglia_20261226.txt` | File che lo script elencherebbe alla lettura delle 21:54, con la soglia del 28/11: array scelti, array fermi al 12/11 (li rilegge B) e altri file (li rilegge A), con i giorni di accesso |
| `cambi_data_accesso_20261226.txt` | Array la cui data di ultimo accesso è cambiata fra le due letture, per data nuova e vecchia |
| `letture_work_data_20261226.txt` | `$WORK/data` è una cartella vera; la destinazione non esiste ancora; su login07 GNU find 4.6.0 accetta la soglia nel formato proposto (il job gira su un nodo di `lrd_all_serial`, non provato) |
| `sha256_strumenti_c1c2_20261226.txt` | sha256 dello script proposto, estratto dal commit `64b17d0c`, e degli strumenti |
| `rilettura_c1c2_20261226.json` | Rilettura in sola lettura della proposta prima del commit: verificatori, rilievi e note, per giro |
| `strumenti/` | Gli strumenti: analisi, previsione degli elenchi, cambi di data, file prima della soglia, copia delle prove, scrittura della rilettura |

## Letture

- **La lettura nuova.** È `../decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh`, lo stesso strumento del 16/12.
  - Girata dal Mac il 26/12 alle 21:54:56, su login07.
  - 26 secondi per `emg2pose`, 28 per `emg2pose_pose`.
  - L'uscita è sul Mac: `~/wearusfm_local/scratch_plan_20261210/riapertura_20261226/letture_e_20261226.txt`.
- **La lettura del 16/12** delle 18:12 è `~/wearusfm_local/scratch_plan_20261210/letture_accessi_emg2pose_sera.txt`.
- **A era in corsa durante la lettura nuova.** A legge i file di contorno di `emg2pose_pose`, di `emg2pose` e degli altri
  dataset, non gli array.
- **Il manifest** è `~/wearusfm_local/manifests_derived_20261015/derived_final/manifest_v1_1_nested_1.json.gz`.
