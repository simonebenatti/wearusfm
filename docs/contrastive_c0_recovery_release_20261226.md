# Linea 3 · recupero C0 da 19.618 a 39.237

**27/12/2026 · nuove scadenze in attesa di review.** [Firma e perimetro](decisioni.md) · [G-1](contrastive_long_release_20261203.md#g-1--quando-un-controllo-ferma-un-solo-braccio) · [proposta approvata](contrastive_49046_recovery_20261226.md) · [preventivo](../results/infra/contrastive_targets_20261118/c0_recovery_20261226/estimate.json).

Il mandato specifico «Procedi con il pacchetto e lancia» assegna a GPT questo checkout e il singolo recupero. Claude rivede il candidato. Per impedire invii doppi, Claude e 3-launcher non inviano questi due ID. La review non richiede una nuova firma di Simone entro il perimetro approvato. Restano sospesi CN, CR, il tratto 39.237 → 49.046 e le valutazioni. L’operatore delle altre fasi resta Claude.

## Perché si rifà la fase

Il job 110748 resta FAILED 1:0, con ricevuta FAILED_REQUIRES_REVIEW. Il [riscontro del 26/12](../results/infra/contrastive_targets_20261118/c0_recovery_20261226/incident.json) identifica la ricevuta, i file e i tempi sugli ultimi 400 record completi. La [raccolta indipendente di Claude](https://github.com/simonebenatti/wearusfm/blob/9171ccea9313bd054adde01881c42666f5740041/results/infra/contrastive_targets_20261118/extension_recovery_20261226/raccolta_claude_20261226/LEGGIMI.md) conferma il passo 33.416 e i 32 file d’archivio. I tempi di attesa hanno assorbito il 57,2% del tempo misurato nei passi della nuova fase, l’83,1% negli ultimi 400. La fase avrebbe sforato il tempo disponibile. Nel blocco finale il rank 2 era già nel backward. L’attesa dei dati per quel batch era conclusa. L’arresto è dovuto al watchdog distribuito, la causa del blocco a monte resta incerta.

Il file al passo 33.000 resta una prova del fallimento. Si usa solo l'archivio WORK di C0 67014911, figlio di 66101775. SHA-256 del checkpoint `19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58`. Il [binding originale](../results/infra/contrastive_targets_20261118/c0_recovery_20261226/original_binding.json) viene verificato sulla release precedente. Restano identici sorgenti di training `3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151`, ricetta C0, 4 rank, 6 worker per rank, ordine, profilo, recupero dello stato completo, neutral_backward_v1, WSD e criteri di verifica. Un aumento del timeout NCCL o dei batch in prefetch cambierebbe i sorgenti coperti da G-1. Mancano evidenze di un beneficio e, per il prefetch, la misura di memoria. Entrambi restano invariati. Il preventivo non presume che il problema sia risolto.

| ID monouso | Risorse | Durata massima | GPU-ore | Ore locali |
|---|---|---:|---:|---:|
| CONTRAST-REC-checkout-20261226 | 4 CPU, 2 GiB | 4 min | 0 | 0,2667 |
| CONTRAST-REC-C0-39237-20261226 | 4 GPU, 32 CPU, 240 GiB | 19 h 10 | 76,6667 | 613,3333 |

Proiezione di solo training 12 h 40 e 50,68 GPU-ore. Richiesta totale 76,6667 GPU-ore e 613,60 ore locali. Con 180 s di OverTimeLimit e 180 s di KillWait per job, inviluppo contabile 77,0667 e 617,20. Il tentativo fallito e il relativo checkout hanno consumato 36,86 e 294,93, contabilizzati separatamente. La proiezione non autorizza altri invii.

## Review tecnica di Claude

La [review del 27/12](https://github.com/simonebenatti/wearusfm/blob/4cc90718a13b1db3f3a3fd58a71134165785bfa1/docs/reviews/claude_review_contrastive_c0_recovery_20261226.md) approva solo il candidato precedente. Per il nuovo blocco esaminare il diff delle scadenze da `fc113746285f7b144efbf3c8622aa859063733c7` sul ramo `codex/contrastive-target-windows-20261118`. Verificare anche la finestra storage con la chat che la gestisce. Da un checkout pulito e staccato del candidato, con la venv di progetto, usare

```sh
GLOO_SOCKET_IFNAME=lo0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts ~/.venvs/wearusfm-tok/bin/python -B -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_c0_*.py tests/cpu/test_contrastive_extension_*.py
bash -n scripts/slurm/c0_recovery.sbatch
PYTHONPATH=src:scripts python3 -B scripts/release/c0_review.py describe
```

Solo con verdetto favorevole riportare **una volta, integralmente**, il blocco restituito da `describe` in `docs/reviews/claude_review_contrastive_c0_recovery_20261226.md`. Pubblicare sul proprio ramo `claude/scaling-49046-ops-20261123` oppure `worktree-claude-training-engine`, comunicare SHA e condizioni. Nessun binding, deploy o invio da parte del revisore.

Riscontro Mac di GPT del 27/12 sul nuovo candidato. Superati 218 test su 218 in 62,88 s, compresa la ripresa Gloo reale su quattro processi. Alla prima esecuzione il sistema aveva impedito la comunicazione locale tra i processi. Superato il controllo Bash. Nell’inventario cambia solo la voce di `scripts/release/c0_recovery.py`. Manifest reale verificato per SHA e riletto con il loader, 18.972 sessioni con peso positivo, 17.074 di posa, 17 dataset.

## Condizioni di invio e conservazione

Prima di ciascun invio ricontrollare ledger, coda e contabilità, saldo, quote, vincoli e reservation, spazio netto, stato dei due scambi e nove cartelle, disponibilità e conservazione degli ingressi, audit, genitori e destinazioni. [Disposizione di Simone del 16/12](https://github.com/simonebenatti/wearusfm/commit/2be43a92927aeae8eb1a578aea176b25315c1432) sulle continuazioni prima degli scambi. Nessun invio durante uno scambio o con modifica programmata degli input della cella. In caso di discordanza sospendere e coordinare con lo storage. La scansione di integrità apre in lettura 72.092 file (18.972 metadati e 53.120 array). Il contenuto resta invariato. Il filesystem può aggiornare la data di ultimo accesso per tutti gli ingressi. Dopo l’avvio aggiornare con lo storage le stime di conservazione, senza fare affidamento su questo effetto.

- Il 27/12 le copie A, B, C1 e C2 risultano concluse fuori dalle radici del loader. Gli [scambi restano sospesi](https://github.com/simonebenatti/wearusfm/blob/2ca8841fc93dc4eae3f8bfcb35f36ba74145ed43/docs/reviews/claude_verifiche_c0_recovery_20261227.md#3-storage) fino alla chiusura o rimozione di C0 e alla comunicazione della linea 3. Nel censimento del 27/12 alle 17:29 CET con il solo stat risultano presenti tutti i file. Il primo ingresso su SCRATCH arriva a 40 giorni dall’ultimo accesso l’08/01/2027 alle 03:47:19 CET. È una stima condizionata alla politica di pulizia. Ricontrollare prima degli invii e sospendere se la conservazione non copre il tratto.
- La [simulazione SLURM del 27/12 alle 17:34](https://github.com/simonebenatti/wearusfm/blob/4cc90718a13b1db3f3a3fd58a71134165785bfa1/docs/reviews/claude_review_contrastive_c0_recovery_20261226_evidence/leonardo/letture03_test_only_20261227.out.txt) stimava la partenza GPU il 02/01/2027 alle 05:09. Il limite precedente era il 28/12 alle 04:20. Si invia appena possibile, con le stesse risorse, ID e durate. La stima può cambiare.
- Scadenze SLURM del **05/01/2027** alle **03:45** per il checkout e **23:30** per il training, ora italiana. Il checkout deve iniziare prima delle 03:41 e il controllo GPU sul nodo deve avvenire prima delle 04:20 CET. Considerare anche il tempo fra fine checkout, validazione sul login e invio GPU. Sottratti i 6 minuti di margine contabile restano 52 h 11 min prima dei 40 giorni e almeno 24 h 24 min prima del 07/01. Scadenza senza inizio, attesa incompatibile o stato ambiguo richiedono riconciliazione. Nessuna ripetizione del comando.
- Riscontro del 27/12, da aggiornare. Alle 17:17 WORK ha 68,5 GiB liberi sul progetto 20147512. Saldo residuo 636.724 ore locali, scadenza progetto 07/01/2027. Partizione boost_usr_prod fino a 24 h, QoS normal senza limite di tempo ulteriore, nessuna prenotazione generale. Contare scritture e impegni delle altre linee, mantenere gli spazi netti del [piano](contrastive_49046_plan_20261216.md#vincoli-prima-del-primo-invio) e verificare assenza di cartelle o ref preesistenti.

## Sequenza operativa GPT

1. Recuperare la review pubblicata. Sul candidato pulito `python3 -B scripts/release/c0_review.py bind-review "$REVIEW_SHA"`. Commit figlio con **solo** `results/infra/contrastive_targets_20261118/c0_recovery_20261226/release_binding.json`. Eseguire `python3 -B scripts/release/c0_review.py check`. Verificare SHA su origin e pubblicare lo stesso SHA su Leonardo come `refs/heads/deploy/contrastive-c0-recovery-20261226`. Conservare il checkout locale pulito a quel commit per i due invii.
2. Per il solo checkout ottenere `sacct -X -n -P -j 110748 -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw`. Salvare solo stdout, senza avvisi SSH. Poi includere anche l’ID di checkout, separato da virgola, nella seconda lettura. Ciascuna prova dura 300 s. Sul Mac eseguire `python3 -B scripts/release/c0_recovery.py command checkout --sha "$SHA" --accounting "$FILE"`, solo dopo la validazione positiva del punto 3 ripetere la preparazione con `C0-39237` e la seconda lettura aggiornata. Il comando chiama il preparatore mac_launcher_command.py. Verificare ID e opzioni prima di passare direttamente i due campi cmd e workdir. Nessun --dopo, requeue o retry. Riconciliare qualunque stato incerto con ledger, nome, commento, sacct e squeue, anche un timeout del socket dichiarato rifiutato.
3. Per la GPU attendere checkout COMPLETED 0:0, log pronto, SHA pulito in sola lettura. Sul login eseguire il controllo seguente nel checkout di campagna, con SHA di deploy già definito.

```sh
export CODE_DIR="$WORK/wearusfm_campaigns/contrastive-c0-recovery-20261226" EXPECTED_SHA="$SHA" TORCH_DIST_INIT_BARRIER=1
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup || exit 2
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 scripts/release/c0_review.py check
python3 scripts/release/c0_recovery.py run --validate-only
```

4. Esigere validazione positiva senza esecuzione. Riconciliare ogni invio con ledger e stato SLURM. Uscite in `$SCRATCH/wearusfm_runs/contrastive-c0-recovery-20261226/{runs,control}/C0-39237`. Su nodo, 1.800 s massimi per la scansione con 8 thread. Controllo dei metadati per SHA, intestazioni NPY, dimensioni e forme dei 53.120 array. Letture a inizio, centro e fine di un massimo di 3 sessioni scelte per impronta per dataset. Questo non è un checksum integrale dei segnali. Rifiutare se il tempo disponibile di 68.700 s meno preparazione scende sotto 45.614 s.
5. Con lo stesso ambiente del login, `python3 scripts/release/c0_recovery.py first-update` controlla il vero passo 19.619. Il monitor campiona le righe complete ogni 10 s, registra avanzamento ogni 300 s, avvisa dopo 180 s di silenzio o quando la stima cumulativa, dopo 500 passi, supera il tempo rimasto. Un allarme può essere transitorio. Consultare stderr e `control/C0-39237/progress.jsonl`. Se dopo 45 minuti manca `input_check.json`, controllare SLURM e il log .err anche in assenza della ricevuta. Chiedere a Simone di valutare l’arresto se la preparazione resta bloccata o se in training mancano progressi per almeno 15 minuti, dopo due riscontri a 5 minuti di distanza senza avanzamento né salvataggio o validazione in corso. Il monitor non termina i rank e non diagnostica un guasto del driver. Nessun altro braccio può partire da questa prova.
6. Richiesti primo aggiornamento verificato, O-A, O-C, profili dei quattro rank, stato di studente, EMA, ottimizzatore, RNG, coda, dose e prefisso delle metriche. Verificare snapshot pre-decay e checkpoint corrente, ricevuta PASSED, due copie e SHA dei file, archivio `$WORK/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237`, sacct COMPLETED 0:0. Raccogliere separatamente i log, i tempi, la contabilità, `progress.jsonl`, `fixed_eval.jsonl`, `fixed_eval_set.json`, `origin_sessions.json`, `pose_panel.jsonl`, `pose_panel_set.json` e `pose_provenance.json`. Riportare la sequenza dei fatti, dalla posa a 19.618 del 17/12 alla decisione tecnica di recupero del 26/12, con la causa a monte ancora incerta. La futura release dovrà riconoscere percorso, ID e binding sostitutivi dopo verifica, prima del 39.238. Nessun avanzamento implicito della vecchia release.
