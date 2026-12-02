# Controprova del rilievo A5-3 (walltime SLURM e tetti)

Esito: il fatto regge, la gravità «importante» no. Gravità corretta: **nota**, da girare come requisito alla review della futura release.

## Il fatto è vero (LETTO)
- Nel candidato 4bef3160 non c'è uno sbatch di training della linea 3. In `scripts/slurm/` ci sono solo `contrastive_preflight_cpu.sbatch`, `contrastive_preflight_gpu.sbatch` e `diagnose_contrastive_common.sbatch` (eseguito: `git ls-tree -r --name-only 4bef3160 scripts/slurm`).
- `scripts/contrastive_job.py:14-17`: `MODES` contiene solo i modi di preflight; `ALLOCATED_SECONDS` = 1800 per i modi GPU. Non esiste un modo training.

## Perché non è un difetto di questo diff (LETTO)
1. **Il candidato non è eseguibile.** `docs/contrastive_training_resume_20261202.md`, ultima sezione: il piano ha `training_approved=false`. La release, l'adattamento delle ricevute, il checkout e i lanci sono «fasi successive» (stessa cosa in `docs/decisioni.md`, voce del 02/12). Lo sbatch e il wrapper di training nascono in quella release, che ha una sua review.
2. **Nessun percorso porta oggi a un training sotto qos dbg.** `contrastive_job.py:62-68` (`build_command`) rifiuta qualunque modo fuori da `MODES`. In più `scripts/contrastive_run.py:169-170` esige `status == "APPROVED_FOR_TRAINING"`. Quindi non si può sprecare budget con lo sbatch da 30 minuti.
3. **Il cancello per fase esiste già e non è stato toccato.** La riga `4 * release["time_limit_s"] / 3600 > by_phase[arm][endpoint]` c'è già alla base d7f62939 (`git show d7f62939:scripts/contrastive_run.py`, riga 158; nel candidato riga 159). Il diff non la cambia.
4. **Il consumo è già limitato dal trainer.** `src/wearusfm/training/run.py:1618`: a ogni passo i quattro rank concordano (`_any_flag`) e si fermano quando superano `time_limit_s`. `contrastive_run.py:188-189` vincola `time_limit_s` della CLI a quello della release. Leonardo addebita il tempo trascorso, non quello richiesto. Un `--time` più largo del tetto costa di più solo se il processo si blocca. Il margine contabile di sei minuti per allocazione del preventivo copre la chiusura dopo il limite.

## Che cosa resta valido
Senza `--time` pari al tetto di fase, un blocco (per esempio NCCL appeso) potrebbe consumare oltre il tetto. È un requisito giusto per la release: sbatch di training con `--time` uguale a `time_limit_s` della fase (o pochi minuti sopra), qos di produzione e controllo dei secondi allocati come nel preflight. Il rilievo va trasferito alla checklist della release. Non blocca e non richiede modifiche a questo candidato.

## Verifiche fatte
- ESEGUITO: elenco degli sbatch nel candidato (10 file, 3 contrastivi, nessuno di training contrastivo).
- ESEGUITO: confronto della riga del cancello fra base e candidato (presente in entrambi).
- LETTO: `run.py:1612-1621`, `contrastive_run.py:140-190`, `contrastive_job.py:1-80`, protocollo e voce di `decisioni.md`.
- Non verificato: comportamento su CUDA/NCCL di un blocco dopo il limite di tempo.
