#!/bin/bash
# Nel clone in sola lettura del commit rivisto (d58b12f0): dove il codice chiama l'accounting di SLURM e se qualcosa cambia
# PATH o LD_LIBRARY_PATH prima della lettura di sacct del controllore. Serve a dire che la sonda copre l'unica chiamata
# a sacct fatta dal nodo. Uso: bash cerca_sacct_nel_codice.sh <cartella del clone>
set -uo pipefail
cd "$1" || exit 2
echo "commit del clone: $(git rev-parse HEAD)"
echo "== sacct, sacctmgr, sstat, sreport nel codice (src e scripts; esclusi submitter e attesa, che girano sul Mac)"
grep -rn -E "\b(sacct|sacctmgr|sstat|sreport)\b" --include="*.py" --include="*.sh" --include="*.sbatch" src scripts \
  | grep -v -E "^scripts/(submit_job|leonardo_watch)\.py" | cut -c1-200
echo "== righe in src/: $(grep -rn -E "\b(sacct|sacctmgr|sstat|sreport)\b" --include="*.py" src | wc -l | tr -d ' ')"
echo "== righe che ESEGUONO sacct (subprocess o run_remote) nei file della release e nel launcher dei training"
grep -n -E "subprocess\.[a-z_]+\(\[\"sacct\"|run_remote\(.*sacct" scripts/release/*.py scripts/contrastive_prepare.py scripts/contrastive_run.py scripts/slurm/contrastive_long_training.sbatch scripts/slurm/lib_code_dir.sh | cut -c1-200
echo "== modifiche dell'ambiente (PATH, LD_LIBRARY_PATH, os.environ scritto) negli stessi file"
grep -n -E "os\.environ\[[^]]+\] *=|os\.environ\.update|os\.putenv|LD_LIBRARY_PATH|export PATH" scripts/release/*.py scripts/contrastive_prepare.py scripts/contrastive_run.py scripts/slurm/contrastive_long_training.sbatch scripts/slurm/lib_code_dir.sh | cut -c1-200
echo "(fine)"
echo "== ricerca piu' larga: scritture di os.environ (assegnazione, update, setdefault, pop, clear, putenv, unsetenv, del) nel codice"
echo "   Python che gira nello stesso processo del controllore prima della lettura: scripts/release, scripts/contrastive_prepare.py, src/"
grep -rn -E "os\.environ\[[^]]+\] *=|os\.environ\.(update|setdefault|pop|clear)|os\.putenv|os\.unsetenv|del +os\.environ" --include="*.py" src scripts/release scripts/contrastive_prepare.py | cut -c1-200
echo "== righe trovate: $(grep -rn -E "os\.environ\[[^]]+\] *=|os\.environ\.(update|setdefault|pop|clear)|os\.putenv|os\.unsetenv|del +os\.environ" --include="*.py" src scripts/release scripts/contrastive_prepare.py | wc -l | tr -d ' ')"
echo "== che cosa cambia l'ambiente nel launcher e in lib_code_dir.sh (module, source, export, cd)"
grep -n -E "^\s*(module |source |export |cd )|^\s*exec " scripts/slurm/contrastive_long_training.sbatch scripts/slurm/lib_code_dir.sh | cut -c1-200
echo "(fine)"
