# Verifica locale riproducibile

## Selezione storica di 504 test

Dal checkout del candidato `4bef3160904bc2b48558fd17c77416634eb07c80`, con zsh o bash, il comando della selezione di 504 test distinti è il seguente. La raccolta è stata riprodotta sul sorgente del candidato. Aggiungere `--collect-only` stampa gli identificativi. Il glob identifica 28 file a quel commit. I cinque file nominati singolarmente completano la selezione.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts
~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider \
  tests/cpu/test_contrastive_*.py \
  tests/cpu/test_ddp_equivalence.py tests/cpu/test_training_ddp.py \
  tests/cpu/test_cn_restart_package.py tests/cpu/test_cn_restart_compare.py \
  tests/cpu/test_cn_restart_end_to_end.py
```

## Pacchetto del 3 dicembre

Sul commit indicato da Simone lo stesso comando include i nuovi test di release. Per verificare direttamente il nuovo perimetro:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts
~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider \
  tests/cpu/test_contrastive_long_*.py \
  tests/cpu/test_contrastive_training_warmup.py tests/cpu/test_contrastive_training_layout.py
bash -n scripts/slurm/contrastive_long_training.sbatch
python3 scripts/release/contrastive_long_jobs.py matrix
```

Il test di equivalenza a politica spenta estrae il trainer storico dal commit di misura e lo esegue in un processo distinto da quello della release. Confronta calibrazione, tre bracci e tre riprese su un piccolo dataset CPU. Per ripeterlo anche su due rank, impostare `WEARUSFM_EQUIVALENCE_RANKS=2`. Per O-A i test a quattro processi confrontano la lettura nativa con un hook di comunicazione in un modello misto e verificano il confine dei tre bracci con prefetch spento e acceso. La prova Gloo richiede la comunicazione locale tra i processi del Mac.

Il test di binding usa un repository Git temporaneo con un ramo di review separato. Il comando di preparazione sul pacchetto consegnato, privo della review finale, deve rifiutare l’invio. I controlli delle sei ricette e delle evidenze storiche sono riproducibili offline. I percorsi reali dei dati, lo spazio e l’accounting effettivo si verificano sul login di Leonardo dopo la review.

**Esito sul Mac.** La selezione attuale comprende 604 test distinti. Tutti superati in quattro gruppi disgiunti: 575 controlli su ricette, evidenze, archivio, lettori e regressioni; 21 nei due file DDP generali; 6 confronti distribuiti delle loss; 2 prove su quattro processi Gloo per i tre bracci con prefetch spento e acceso. La prova a politica spenta compresa nei 575 usa un rank. Nelle prove Gloo il confronto con un hook indipendente conferma che il reducer espone i gruppi usati dalla comunicazione sul Mac. Su Leonardo il primo riscontro a 5.000 e 5.001 avverrà nelle allocazioni firmate. Controllati anche la sintassi dello sbatch, la matrice, il rifiuto del pacchetto privo di binding e il contenuto canonico scritto dal trainer per tutte e sei le ricette.
