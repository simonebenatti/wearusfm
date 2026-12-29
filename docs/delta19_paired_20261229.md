# DELTA e C0 a 19.618 passi sui 15 utenti di sviluppo

29/12/2026 · Ramo `codex/delta19-paired-20261229` · [Piano e costi](../results/infra/backbone_delta_20261217/evaluation_19618_20261229/plan.json)

Simone ha autorizzato l'intera catena dopo review favorevole di Claude 2. GPT è l'unico operatore. Il commit sottoposto a review contiene questa scheda, il piano e il codice. Alla pubblicazione della proposta non è partito alcun job DELTA19.

## Domanda scientifica

A pari numero di esempi, la correzione temporale locale aiuta il 30M a seguire il movimento? Leggere separatamente il recupero di ampiezza, il tempo degli avvii e la stabilità in quiete. Una maggiore escursione può anche produrre falsi avvii. Un miglioramento dell'errore centrato può coesistere con un errore elevato sulla postura assoluta.

Questa è una lettura **intermedia e descrittiva** su dati di sviluppo, con un solo seme. Niente selezione, promozione o arresto in base ai punteggi. Resta in vigore [C-1 del 17 dicembre](decisioni.md#L8495) sulla PoseHead nativa dei due teacher EMA a **49.046**. Senza C0 valido a quella dose il primario rimane indisponibile. Le estensioni dei training hanno una gestione separata. Il confronto qui è solo DELTA contro C0 a 19.618. Nessun aggiornamento del FM, nessuna nuova loss o classificazione.

## Provenienza e controlli

| Modello | Training | Checkpoint in $WORK/wearusfm_runs/archive | Calcolo sui dati di posa |
|---|---|---|---|
| C0 | 67014911 | `contrastive_targets_long_20261203/C0/19618/checkpoint.pt` | Riutilizzo delle predizioni CE19 110271 e del rapporto ridge 110549 |
| DELTA | 421898 | `backbone_delta_20261217/train-start/checkpoint.pt` | Un'estrazione sul train ridotto e sulla validazione, più una ridge |

Le impronte complete sono nel piano e in [jobs.py](../scripts/delta19/jobs.py). Il 29/12 su Leonardo i sei file di `$SCRATCH/wearusfm_runs/results/contrastive-eval19618-20261216/C0-pose` corrispondono al [censimento CE19](../results/infra/contrastive_targets_20261118/evaluation_19618_20261216/pose_execution_20261216/products.json). La convalida avviene di nuovo sul nodo. Verificare anche la storia contabile dei quattro job, ricevute, archivi, assenza di STOP, dosi, ricette, identità dei teacher e input. A parità di configurazione cambia solo `model.temporal_delta`. Controllo P-1 a 5.000 e 19.618 su origini ordinate e learning rate, con 627.776 finestre complessive e [impronte già pubblicate](../results/infra/backbone_delta_20261217/panel_interim_20261229/panel.json). I due traguardi successivi restano alla verifica finale.

Il codice di valutazione integra le correzioni F-1, T-1/CE19 e G-1 di `505a893a` nella base `5427be85` con merge `a2262141`. I training restano sui rispettivi SHA. Per la nuova estrazione riutilizzare selezione, ambiente numerico e funzioni CE19 con caricamento rigoroso della rete DELTA. Rimuovere solo il proiettore contrastivo dopo verifica del teacher. Niente modifica ai file storici. Inventario degli input invariato fra CE19, inizio e fine estrazione. Una diversa identità dei dati, ambiente o supporto ferma la fase.

## Misure da leggere separatamente

1. **Testa nativa**, teacher EMA congelato, segnale completo. Applicare il [protocollo sui 15 utenti](https://github.com/simonebenatti/wearusfm/blob/66a7473f/docs/real_pose_paired_protocol_20261202.md) e le [regole delle traiettorie](https://github.com/simonebenatti/wearusfm/blob/6c379c1a/docs/trajectory_pose_protocol_20261216.md). Verificare le stesse chiavi ordinate, maschere, statistiche e bersagli per entrambi i modelli. Sono 1.950 registrazioni, 18.548 finestre disgiunte di 4 s, 160 patch a 25 ms, 20 angoli e ritaglio [6,154). Le finestre valide sono 16.647. Soglia sulla varianza dell'intera finestra ≥ 0,2574231028556824 prima del ritaglio, 8.329 dinamiche, 8.327 utilizzabili dopo centratura e 20.119.920 angoli validi centrati.
2. **Movimento e livello**. Per giunto e finestra con almeno due centri validi, centrare separatamente predizione e bersaglio standardizzati sugli stessi tempi. E_dyn è il rapporto tra somma degli errori quadratici centrati e somma dei quadrati dei bersagli centrati. Riportare riduzione percentuale 100 × (1 − E_dyn DELTA / E_dyn C0), positiva se migliora, correlazione centrata ρ, rapporto delle varianze r e termine di ampiezza (√r − ρ)². Per gli altri contrasti usare DELTA meno C0. MAE in gradi su tutte le finestre valide con uguale peso per utente. Su blocchi disgiunti da 10 patch, senza filtro dinamico, separare errore di livello in quiete (escursione vera ≤2°) e moto (≥10°) e RMS in quiete. Per gli avvii main/core, abbinare uno a uno stesso giunto e segno entro ±250 ms. Riportare denominatori, persi, senza coppia, ritardo e anticipo. Includere ampiezze ai picchi e copertura degli estremi.
3. **Ridge secondaria**. Lettore lineare sui latenti congelati prima del proiettore. Riusare il rapporto C0 autenticato, su DELTA rifare solo il fit del lettore con stessa selezione CE19, 40 utenti di training, 200 registrazioni, 1.907 finestre, stessi gruppi di validazione interna e stessa griglia. I 15 utenti esterni al fit non scelgono la regolarizzazione. Verificare identità del supporto train e validazione. Se la selezione resta al bordo irrisolto, sospendere il contrasto ridge. Confrontare ridge con ridge. Il confronto nativo usa esclusivamente le due PoseHead. Un possibile divario tra lettori orienta la diagnosi e non dimostra causalità.
4. **Incertezza**. Intervalli percentili al 95% con 2.000 estrazioni appaiate dei 15 utenti ordinati, seme 20261102. Ricostruire rapporti, media fra utenti e RMS a ogni replica. Contare le repliche indefinite e non pubblicare l'intervallo se ne manca una. Tenere gli errori Monte Carlo dei limiti per le misure native. Nessun verdetto C-1 intermedio. I risultati non stimano la variabilità fra semi.
5. **Diagnostica sul train**. Eseguire [A-1, P-2 e P-3](backbone_delta_execution_20261217.md) separatamente dalla validazione. Riprodurre gli 8 esempi iniziali di ciascuno dei quattro rank, prima su CPU per verificare l'accesso, poi in sequenza su una GPU. Confrontare le origini col log di training, gli hash di chiavi e maschere tra CPU e GPU e i conteggi di supporto col collaudo. Teacher mascherato e completo sugli stessi segnali. Misurare il rapporto tra norme della correzione δ e del percorso globale z prima della fusione, la sensibilità alle maschere e lo scarto RMS delle predizioni in gradi. Separare i centri con canali stabili e cambiati. Verificare variazione dei pesi del ramo e momenti Adam associati per nome. La breve diagnostica usa anche C0, senza rifare la sua estrazione sui 15.

## Preventivo

| Fase | Dipende da | CPU | GPU | GiB RAM | Stima min | Limite min | Core-ore richieste |
|---|---|---:|---:|---:|---:|---:|---:|
| checkout | quattro precedenti verificati | 4 | 0 | 2 | 2 | 4 | 0,267 |
| verify | checkout | 2 | 0 | 30 | 8 | 15 | 0,50 |
| extract | verify | 8 | 1 | 100 | 75 | 120 | 16 |
| paired | extract | 2 | 0 | 30 | 10 | 45 | 1,50 |
| ridge | extract | 8 | 0 | 30 | 3 | 45 | 6 |

Stima di lavoro di **1,25 GPU-ore e 11,13 core-ore**, circa **1 h 35 min** con le due analisi CPU in parallelo. Limiti richiesti **2 GPU-ore e 24,27 core-ore** incluse le CPU del job GPU. Somma dei limiti sul percorso parallelo 3 h 04 min, in serie 3 h 49 min. Escluse code, passaggi operativi ed eventuale tolleranza Slurm alla terminazione. Contabilizzare l'uso effettivo a consuntivo. Senza rilanci.

Riferimenti di dicembre per l'estrazione C0 3.640 s, CR 3.567 s, CN terminata per timeout a 3.807 s. I 75 min stimati includono diagnostica e controlli. La stima CPU è indicativa, basata su circa 2,5 s per 192 finestre sintetiche di traiettorie e meno di due minuti per il precedente fit ridge, più margine per letture e hash. Prima dell'estrazione completa confrontare il pilot sulle medesime forme con CE19 (due riscaldamenti e sei misure). Richiedere arrotondamento per eccesso di tempo trascorso + 300 s + 3.807 s × 1,30 × max(1, rapporto tempi DELTA/C0) entro 7.200 s. Anche il fit ridge deve superare il controllo temporale CE19 sul solo train.

Al 29/12 ore 17:56 CET quota progetto WORK 20147512 con 63,806 GiB liberi. Delle riserve di 10 GiB per DELTA e 15 GiB per la contrastiva, 2,465 e 1,413 GiB rispettivamente sono già scritti nello stesso progetto. Detratto il residuo delle due riserve e altri 0,75 GiB per codice, checkout e ricevute DELTA19, restano **41,934 GiB**. Prima del deploy e degli invii rifare il conto sulle prenotazioni correnti e fermarsi sotto 40 GiB. Su SCRATCH prevedere 12 GiB temporanei e controllare almeno 12 GiB liberi all'avvio delle fasi. Nessuno spostamento o rinnovo degli archivi esistenti.

## Consegna operativa

- Claude 2 pubblica su `claude/scaling-49046-ops-20261123` la review in `docs/reviews/claude_review_delta19_paired_20261229.md`. Solo se favorevole, una sola riga autonoma `APPROVED <SHA completo del candidato>` senza altri caratteri. Lo SHA del commit di review è distinto da quello del candidato. Prima di ogni fase aggiornare origin, verificare ascendenza, contenuto invariato e specifica approvazione. Una correzione che cambia lo SHA richiede nuova review.
- Dopo il via della review, verificare ledger, quote, storage, dati, account, assenza dei cinque ID e delle directory nuove. Pubblicare solo lo SHA approvato su `leonardo:refs/heads/deploy/delta19-20261229` e verificare lo SHA remoto. Il checkout dedicato si crea sul nodo in `$WORK/wearusfm_campaigns/delta19-20261229`. Scadenza Slurm 06/01/2027 ore 23:30 CET.
- Nel checkout locale pulito, con `PYTHONPATH=src:scripts`, usare `python3 -B -m delta19.launch matrix` per ispezionare il piano. Per ogni fase usare `python3 -B -m delta19.launch parents "$CELL" --sha "$SHA" --review "$REVIEW"`. Salvare fuori dal checkout le sole righe aggiornate di `sacct -n -P -X -j ID1,ID2 -o JobIDRaw,JobName,State,ExitCode` per gli ID esatti restituiti. Entro 300 s usare `python3 -B -m delta19.launch command "$CELL" --sha "$SHA" --review "$REVIEW" --accounting "$FILE"`. Il modulo prepara con `mac_launcher_command.py` e il submitter comune. Passare direttamente i campi cmd e workdir all'esecutore, una sola volta.
- Controllare ricevute e `COMPLETED 0:0` fino a verify prima di impegnare la GPU. Si possono accodare paired e ridge in parallelo con dipendenza afterok da extract. Sul nodo verificare il genitore e l'inventario dei suoi prodotti prima di usarli. Risultati in `$SCRATCH/wearusfm_runs/delta19-20261229/<fase>/out` e ricevute nella directory superiore. Un ID esistente si riconcilia. Un errore, un timeout o una discrepanza sospendono la fase. Vietati retry automatici, sostituzioni di dati e riduzioni del supporto.
- Alla raccolta verificare esiti, SHA e risorse. Conservare ricevute e aggregati nel ramo, dati individuali e pesi fuori da Git. Se una lettura è incompleta, dichiararlo esplicitamente. Aggiornare decisioni, registro in entrambe le sezioni, commit e push verificato.

### Verifica locale riproducibile

```bash
PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/.venvs/wearusfm-tok/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/cpu/test_delta19_*.py tests/cpu/test_backbone_delta*.py tests/cpu/test_eval19618_*.py \
  tests/cpu/test_tokenizer_pose_readout.py tests/cpu/test_tokenizer_evaluation.py tests/cpu/test_random_encoder.py \
  tests/cpu/test_contrastive_extension_jobs.py tests/cpu/test_logsquare_evaluation.py \
  tests/cpu/test_consolidation_long_common.py tests/cpu/test_scaling_evaluation.py tests/cpu/test_tokenizer_train.py
```
