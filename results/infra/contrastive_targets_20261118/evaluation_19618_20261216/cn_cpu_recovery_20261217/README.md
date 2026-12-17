# Posa della linea 3 a 19.618 passi · 17 dicembre 2026

**Nessuna delle due contrastive mostra il beneficio utile del 2% su E_dyn.** Il controllo C0 rimane il riferimento per questa lettura. Il [rapporto con tutte le metriche](report.md) confronta tre teacher T100-G da 30M, congelati e letti prima del proiettore. Si usa la stessa ridge sulla media dei 64 latenti a ogni istante. Si valutano le stesse 8.327 finestre dinamiche utilizzabili di 15 utenti esclusi dal fit, con 20.119.920 valori validi.

| Primo braccio rispetto al secondo | Calo relativo di E_dyn | IC simultaneo 99,444% | Utenti con errore minore | Stima escludendo un utente alla volta |
|---|---:|---:|---:|---:|
| InfoNCE rispetto a C0 | +0,266% | [−0,269 … +0,918]% | 8/15 | [+0,120 … +0,351]% |
| Rank-N-Contrast rispetto a C0 | +0,219% | [−0,069 … +0,556]% | 12/15 | [+0,142 … +0,297]% |
| InfoNCE rispetto a Rank-N-Contrast | +0,048% | [−0,440 … +0,553]% | 6/15 | [−0,058 … +0,114]% |

Gli intervalli simultanei includono zero e i limiti superiori restano sotto l’1%. Per Rank-N-Contrast rispetto a C0 l’IC 95% nominale è appena positivo, ma nella famiglia di nove confronti il segno rimane incerto. La stima aggregata pesa l’errore complessivo. Il conteggio degli utenti e il controllo a esclusione singola sono descrittivi aggiunti dopo la lettura. La piccola differenza diretta cambia segno escludendo un solo utente.

InfoNCE ha la correlazione centrata più alta (0,4033), ma le predizioni della ridge hanno solo il 12,18% della varianza reale, contro il 17,15% di C0 e il 15,80% di Rank-N-Contrast. La selezione sui soli 40 utenti di training ha scelto α = 1.000.000 per InfoNCE e 100.000 per gli altri due, tutte risolte all’interno della griglia. Quindi l’appiattimento osservato riguarda la combinazione tra rappresentazione e lettore. Non è attribuibile alla sola loss. C0 conserva il MAE più basso (0,30036 rad). Il riferimento storico T100-G ha E_dyn 0,83893 e differisce anche per bersagli e infrastruttura.

Un seme per braccio, validazione di sviluppo e supervisione di posa. L’incertezza misurata riguarda i 15 utenti a checkpoint fissi. Questa lettura lascia aperta la classificazione P1 ed EPN612. Nessun giudizio congiunto, nessuna estrapolazione a 49.046.

## Verifiche e limiti operativi

- [Regola fissata prima dei fit](https://github.com/simonebenatti/wearusfm/blob/a99c9be94da43f7e7d2918681dde3eeb79d68d50/docs/contrastive_pose_recovery_20261217.md) e [stato SLURM originale](../pose_execution_20261216/accounting.psv). G-1 verificata sui tre genitori. CN 110247 resta TIMEOUT, i job 110307 e 110586 restano cancellati. I file sono stati copiati in sola lettura dal servizio dati. Il recupero ha usato il Mac, senza invii, GPU o modifiche ai file di Leonardo.
- Le tre ricevute locali [C0](C0.json), [CN](CN.json) e [CR](CR.json) registrano gli SHA prima e dopo il calcolo, il contesto e le statistiche per utente. Tutti i sei NPZ corrispondono alle impronte del 16/12. Selezione, bersagli, maschere, ordine e denominatori coincidono con il riferimento. Verificati checkpoint CN, ricetta, dose, EMA, esclusione dei quattro tensori del proiettore, benchmark e provenienza train. La cache val di CN è stata validata sul Mac, manca la ricevuta GPU finale. Nessuna rilettura dei segnali grezzi. Il recupero non trasforma l’esecuzione originale in PASSED.
- C0 e CR riproducono α e supporto di Leonardo. Massimo scarto assoluto su E_dyn, correlazione, rapporto di varianza e MAE pari a 1,254 × 10⁻¹⁰ per C0 e 3,634 × 10⁻¹¹ per CR, sotto 10⁻⁶. I tre fit con i controlli hanno richiesto circa 106 secondi sul Mac. Nessun consumo aggiuntivo su Leonardo.
- [Verifica supplementare](cn_residuals.json) dopo la misura. La testa di posa del teacher CN, applicata in FP32 ai latenti arrotondati a FP16, riproduce le predizioni salvate con scarto L2 relativo di 0,00529% sul train e 0,00518% su val. È un controllo di coerenza interna. Le predizioni della testa non entrano nella ridge.
- [Ricalcolo indipendente](recheck.json) dalle somme per utente, con verifica dell’identità fra errore centrato, correlazione e rapporto di varianza. Usate le molteplicità dei 100.000 ricampionamenti appaiati per verificare i tre contrasti e il verso inverso CN/CR. [Dati e bootstrap](report.json), SHA-256 `9dd23e09ca9bdad916b1ef0ca2b1ae75b287617f2e90b3be72e96cf7544b2a3c`.

## Riproduzione

Dalla radice del ramo scientifico, con Python 3.11.14, NumPy 2.3.5 e Torch 2.14.0. Usare un checkout pulito indipendente del [deploy](https://github.com/simonebenatti/wearusfm/commit/be9aef3169bc55926a33b9ab3bd73696f92c4ad4) in `DEPLOY`, le cartelle C0, CR, CN in `CACHE` e una cartella nuova in `OUT`. Ogni cartella contiene train_subset.npz e val.npz. CN include anche checkpoint.pt, config.json, phase_receipt.json, release.json e summary.json dell’archivio WORK. Per verificare soltanto la statistica basta eseguire recheck.py sul report.json pubblicato, con NumPy.

```sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 BLIS_NUM_THREADS=8
export PYTHONPATH="$DEPLOY/src:$DEPLOY/scripts"
R=results/infra/contrastive_targets_20261118/evaluation_19618_20261216/cn_cpu_recovery_20261217
python -B scripts/release/ce19_cpu_recovery.py "$CACHE" "$OUT" C0 CR CN report
python -B "$R/recheck.py" "$OUT/report.json"
python -B "$R/verify_cn_cache.py" "$CACHE/CN"
```

I tempi e le impronte dei file che li includono possono variare. 92 test CPU superati con il comando seguente.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src:scripts python -B -m pytest -q -p no:cacheprovider tests/cpu/test_ce19_cpu_recovery.py tests/cpu/test_eval19618_pose.py tests/cpu/test_eval19618_extract.py tests/cpu/test_contrastive_compare.py
```
