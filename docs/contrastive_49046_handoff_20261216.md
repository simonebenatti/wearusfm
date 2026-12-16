# Linea 3 · Consegna a Claude per le due continuazioni WSD

**16/12/2026 · REVIEW_REQUIRED.** [Piano e preventivo](contrastive_49046_plan_20261216.md) pubblicati a [36412bf3](https://github.com/simonebenatti/wearusfm/commit/36412bf3853a19ece1e18445baf4c8a7b77abb15). Questo documento fa parte del candidato successivo, sul ramo `codex/contrastive-target-windows-20261118`. Il candidato consente la review. Solo il commit figlio con il vincolo di review consente la preparazione degli invii. Claude «0- leggi le tabelline» è l’unico operatore. GPT cura la lettura scientifica. Nessun invio o rifacimento fa parte della preparazione.

## Per il revisore

Esaminare il diff dal piano al candidato e la corrispondenza con la campagna del 03/12. Conservare G-1 e i tre risultati a 19.618. I bracci ammissibili avanzano indipendentemente da loss, posa e classificazione. Una variazione di matrice per un genitore mancante va risolta secondo G-1 prima del rilascio. Il generatore attuale richiede tutte e tre le ricevute. Non sostituire i job con altri ID.

| Controllo | Evidenza da verificare |
|---|---|
| Calendario e provenienza | [Ricette](../scripts/release/contrastive_extension_recipe.py), [runner](../scripts/contrastive_run.py) e [inventario](../results/infra/contrastive_targets_20261118/extension_49046_20261216/inventory.json). Solo `max_steps` cambia. Il primo genitore appartiene a `08f92811`, il secondo al medesimo deploy dell’estensione. Le eccezioni scientifiche del 03/12 restano legate alle prove originarie. |
| Ripresa | [Trainer](../src/wearusfm/training/run.py), [politica](../src/wearusfm/training/ddp_resume.py), [gruppi DDP](../src/wearusfm/training/ddp_layout.py). Student, EMA, AdamW, monitor, firma dati, ordine di lettura, RNG per rank e coda con copertura. Preparazione neutra prima di 19.619 e 39.238. Il riferimento storico di 19.619 è l’ultima misura a 5.001. |
| Prove di fase | [Lettore](../scripts/release/contrastive_extension_readout.py). Rilettura delle ricevute storiche con i sorgenti storici, profili e impronte su quattro rank, 270 parametri, prefisso delle metriche identico e controlli sugli aggiornamenti aggiunti. L’ultimo blocco di copertura incompleto rimane descrittivo. |
| Operatività | [Vincolo](../scripts/release/contrastive_extension_binding.py), [controller](../scripts/release/contrastive_extension_jobs.py) e [launcher](../scripts/slurm/contrastive_extension_training.sbatch). Verificare anche i tre moduli `contrastive_long_{binding,jobs,readout}.py` che condividono la verifica Git, l’archiviazione e la lettura storica. |
| Costo | [Preventivo](../results/infra/contrastive_targets_20261118/extension_49046_20261216/estimate.json). Un checkout e sei job, **194,6667 GPU-ore e 1.557,60 ore locali richieste**. Inviluppo 197,0667 e 1.577,20. Tenere separati vecchio consuntivo, rifacimenti e valutazioni. |

Il digest scientifico passa da `ff722178f13e83a394d30143dac6fdb8b21a248b9305db281c581b020c2d1103` a `3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151`. SHA-256 dell’inventario `8ac57c576c6d0dcf01005b27f9d010afb1946aadbd3b4607ef63288b2654c861`, del preventivo `513494994216da14a53f558bf21b4df34497a67cc1c65d9b940dc4795d116039`. Verificare l’identità del candidato con `git rev-parse HEAD` e la punta pubblicata. Un cambiamento successivo richiede una nuova corrispondenza con la review.

### Verifiche locali riproducibili

Dal checkout con la storia Git del progetto, inclusa la versione storica `d58b12f0`, su Mac.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts
PY="$HOME/.venvs/wearusfm-tok/bin/python"
"$PY" -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_extension_*.py --tb=short
bash -n scripts/slurm/contrastive_extension_training.sbatch
python3 scripts/release/contrastive_extension_jobs.py matrix
python3 -c 'from release.contrastive_extension_jobs import verify_sources, budget; print(verify_sources(), budget()["requested"])'
```

**149 test dedicati superati** (24 ai confini, 26 sul controller e sul vincolo, 56 su ricette e ammissione, 43 sul lettore). Il test Gloo usa il trainer con quattro processi, prefetch, modello ridotto e calendario 2 → 4 → 8 → 10. Per C0, CN e CR, ai due ultimi confini lo stato scientifico coincide bit per bit con quello del continuo e lo stato salvato coincide con la copia WSD. Il caso con quattro GPU e NCCL resta da verificare nella prima cella di ciascuna fase. Su sei config generate in cartella temporanea il comando del runner con `--recipe-only` ha restituito `recipe_valid=true`, `release_valid=false` e gli SHA dell’inventario. I casi positivi dei genitori ancora pendenti sono sintetici nei test.

La selezione più ampia ha dato **724 test superati** durante lo sviluppo, prima dell’aggiunta degli ultimi casi. La selezione corrente comprende anche i test dedicati. I conteggi dei due giri si sovrappongono.

```bash
"$PY" -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_*.py \
  tests/cpu/test_ddp_equivalence.py tests/cpu/test_training_ddp.py \
  tests/cpu/test_cn_restart_package.py tests/cpu/test_cn_restart_compare.py \
  tests/cpu/test_cn_restart_end_to_end.py --tb=short
```

## Dalle ricevute al deploy

1. **Raccogliere i genitori veri.** Il codice si può rivedere subito. Attendere la conclusione di C0 67014911, CN 21714 e CR 21716 prima del blocco finale. Verificare la raccolta a 5.000 e 19.618 con l’operatore storico, lo stato `PASSED`, gli SHA e le coppie di ricevute SCRATCH/WORK. Aggiornare il consuntivo storico. Confrontare `ElapsedRaw / 14618` con i secondi per update previsti per CN e CR. Se applicando la regola del piano la richiesta necessaria cresce, sospendere per rivedere il preventivo. Il preventivo del 16/12 resta il riferimento originario.
2. **Preparare sul Mac una cartella esterna al checkout** indicata da `PARENT_DIR`. Copiarvi senza riserializzazione le tre `$WORK/wearusfm_runs/archive/contrastive_targets_long_20261203/<braccio>/19618/phase_receipt.json` come `C0-19618.json`, `CN-19618.json`, `CR-19618.json`. Verificare gli SHA contro WORK. Salvare come `parents.sacct` il solo stdout delle tre righe del primo comando. Usare il secondo per il consuntivo separato.

```bash
sacct -X -n -P -j 67014911,21714,21716 -o JobIDRaw,JobName,State,ExitCode
sacct -X -n -P -j 67014911,21714,21716 -o JobIDRaw,ElapsedRaw,AllocCPUS,AllocTRES
```

3. **Review e risorse.** La [review del piano](https://github.com/simonebenatti/wearusfm/blob/91f117de06e58c08561a8d55faaeb205d8a9e248/docs/reviews/claude_review_contrastive_49046_plan_20261216.md) registra il via di Simone al tetto per i tre bracci. Verificare che le richieste vi rientrino e che le risorse siano disponibili. Le 102,98 GPU-ore sono una proiezione. Dal candidato pulito produrre il blocco seguente. Solo in caso di approvazione Claude riporta una sola copia dell’output completo in `docs/reviews/claude_review_contrastive_49046_20261216.md` sul ramo `worktree-claude-training-engine`, con il riferimento di budget e il verdetto. Pubblicare e verificare lo SHA completo della review.

```bash
python3 scripts/release/contrastive_extension_binding.py describe "$PARENT_DIR"
```

4. **Operatore sul Mac.** Usare un ramo di rilascio proprio basato sullo stesso candidato pulito. `REVIEW_SHA` è il commit della review di Claude. Il solo file da aggiungere nel commit figlio è quello indicato. Confrontare il risultato di `check` con candidato, review, genitori e SHA locale, poi verificare lo stesso SHA sui due remoti. In caso di riferimento già occupato fermarsi e riconciliare.

```bash
git fetch origin worktree-claude-training-engine
python3 scripts/release/contrastive_extension_binding.py bind-review "$REVIEW_SHA" "$PARENT_DIR"
PIN=results/infra/contrastive_targets_20261118/extension_49046_20261216/release_binding.json
git add -- "$PIN"
git commit -m "Linea 3, vincolo di review e genitori effettivi per 49.046" -- "$PIN"
DEPLOY=$(git rev-parse HEAD)
python3 scripts/release/contrastive_extension_binding.py check
git push origin HEAD:refs/heads/claude/contrastive-extension-release-20261216
git ls-remote origin refs/heads/claude/contrastive-extension-release-20261216
git push leonardo HEAD:refs/heads/deploy/contrastive-extension-20261216
git ls-remote leonardo refs/heads/deploy/contrastive-extension-20261216
```

## Invii riservati all’operatore

Prima di qualsiasi invio seguire i [vincoli del piano](contrastive_49046_plan_20261216.md#vincoli-prima-del-primo-invio). In particolare attendere la conclusione degli scambi storage a coda utente vuota e la verifica delle nove cartelle. Concordare entro il 22/12 la conservazione per tutta la campagna delle registrazioni reali su SCRATCH e della posa. Verificare audit, manifest, durate, scale e statistiche dopo gli scambi. Il controllo dei percorsi attesta la presenza corrente dei file, senza garantire la durata della loro conservazione. Aggiornare saldo, quote, reservation, manutenzione, impegni e spazio prima di ciascun invio. Verificare che siano liberi ID, destinazioni e cartella del checkout al momento di crearla.

**Preparazione sul Mac.** Il sottocomando `command` chiama il preparatore condiviso `mac_launcher_command.py`. Verificare nome, SHA e risorse. Passare i soli campi `cmd` e `workdir` restituiti allo strumento di esecuzione. Tenere distinti preparazione, invio, raccolta. Un tentativo per ID, `--agente claude`, ledger comune, niente `--dopo` o retry. Registrare la ricevuta e la partenza di ogni ID.

```bash
python3 scripts/release/contrastive_extension_jobs.py command checkout --sha "$DEPLOY"
```

**Ingresso su Leonardo.** Dopo il checkout richiedere `COMPLETED 0:0`, messaggio di checkout pronto, albero pulito e in sola lettura. Impostare `DEPLOY` allo SHA verificato, `CELL` alla cella ammessa. Ripetere per ogni cella dal nodo di login. Il login verifica gli input congelati, le radici e i genitori senza percorrere l’intero corpus. Richiedere `recipe_valid=true`, `release_valid=true`, `execution_started=false`, impronte di ricetta e sorgenti dell’inventario.

```bash
cd "$WORK/wearusfm_campaigns/contrastive-extension-20261216"
test "$(git rev-parse HEAD)" = "$DEPLOY"
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export EXPECTED_SHA="$DEPLOY" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/release/contrastive_extension_binding.py check
python3 scripts/release/contrastive_extension_jobs.py run "$CELL" --validate-only
sacct -X -n -P -j "$PARENT_JOB" -o JobIDRaw,JobName,State,ExitCode
```

Durante la preparazione su nodo di calcolo il controller verifica le sessioni con peso positivo, nell’ordine delle radici del loader, con al massimo otto thread. Verifica presenza e dimensione dei file EMG e degli array della posa. Nel file `control/<cella>/input_check.json` registra conteggi e secondi di preparazione, compresi i controlli del genitore e la copia. Confrontare i conteggi fra celle. Il limite di esecuzione effettivo è il massimo verificato sul login meno questi secondi, arrotondati per eccesso. Se resta meno del tempo per gli aggiornamenti stimato sul riferimento più lento, il training si ferma prima del primo passo. La scansione è inclusa nel tetto, la stima di 102,98 GPU-ore riguarda il training. Per valutare l’incidenza della preparazione, 300 s per ciascuna delle sei celle aggiungono 2 GPU-ore rispetto alla stima, entro il tetto. Il costo effettivo si legge dal primo controllo.

Per ogni cella salvare sul Mac in `SACCT_FILE` la singola riga corrente dell’ultimo comando, al massimo 300 secondi prima della preparazione. A 39.237 `PARENT_JOB` è il checkout. A 49.046 è il job a 39.237 del proprio braccio, con archivio riletto e ricevuta valida. I controlli storici sono aggiuntivi. Le tre continuazioni non condividono alcuno stato di training.

| Destinazione | Primo invio da solo | Altri due invii |
|---|---|---|
| 39.237 | `C0-39237` | `CN-39237`, `CR-39237` dopo la prova di C0 a 19.619 |
| 49.046 | Il primo braccio ammesso a 39.237, in ordine di disponibilità e senza selezione sui punteggi | Ciascuno dopo la prova a 39.238 del primo e la propria ammissione a 39.237 |

**Primo invio di ciascuna dose**, dal Mac.

```bash
python3 scripts/release/contrastive_extension_jobs.py command "$CELL" --sha "$DEPLOY" --prerequisite-sacct "$SACCT_FILE"
```

**Prova di avvio**, dal checkout su Leonardo nello stesso ambiente. `LEAD` è la prima cella inviata alla dose. Verificare il job in esecuzione o completato con successo. Attendere la scrittura di `control/$LEAD/release.json` e il primo vero aggiornamento. Controllare anche i conteggi di `input_check.json`. Conservare come `PROOF_FILE` sul Mac il JSON completo di stdout corrispondente a `FIRST_UPDATE_VERIFIED`, con numero SLURM, deploy, quattro profili, O-A e quattro ricevute O-C. `WAITING_FIRST_UPDATE` richiede soltanto di attendere. Un errore di controllo richiede diagnosi.

```bash
python3 scripts/release/contrastive_extension_jobs.py first-update "$LEAD"
```

**Altri due invii alla stessa dose**, dal Mac, ciascuno dopo il rispettivo controllo di ingresso e accounting aggiornato. Ferma restando la disponibilità di quota, possono procedere in parallelo.

```bash
python3 scripts/release/contrastive_extension_jobs.py command "$CELL" --sha "$DEPLOY" \
  --prerequisite-sacct "$SACCT_FILE" --first-proof "$PROOF_FILE"
```

## Raccolta e arresti

- SCRATCH in `$SCRATCH/wearusfm_runs/contrastive-extension-20261216/{runs,control}/<cella>`. WORK in `$WORK/wearusfm_runs/archive/contrastive-extension-20261216/<braccio>/<dose>`. Il controller copia il genitore su SCRATCH e salva su WORK ogni nuovo `checkpoint.pt`, la copia `checkpoint_predecay.pt` o `checkpoint_postdecay.pt`, riepilogo, config, log cumulativo, prove DDP, profili e ricevuta con dimensioni e SHA. Il genitore resta intatto.
- Richiedere `COMPLETED 0:0`, `phase_receipt.json` identico su SCRATCH e WORK, stato `PASSED` senza errori, dose, SHA e file riletti. Archiviare separatamente anche `.out`, `.err`, prove dei primi passi, accounting e riferimenti del ledger. Pubblicare ricevute e consuntivo distinguendo richiesto, effettivo e margine. Conservare i checkpoint su WORK.
- Timeout, arresto numerico, anomalia di ripresa o archivio incompleto fermano il braccio. Per un guasto potenzialmente comune o la mancata prova del primo aggiornamento sospendere anche gli invii che ne dipendono. Un avviso USR1 va riportato con l’esito effettivo. Riconciliare ogni invio ambiguo prima di agire. Nessun riuso di ID o cartelle, nessuna estrazione o valutazione a valle compresa.
