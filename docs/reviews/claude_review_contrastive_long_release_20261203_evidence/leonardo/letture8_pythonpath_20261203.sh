date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== sul login, nell'ambiente del launcher dei training: che cosa succede a numpy se PYTHONPATH viene sostituito invece che esteso"
echo "   (sola lettura, cartella di lavoro /, PYTHONDONTWRITEBYTECODE=1; il checkout di campagna non viene toccato)"
(
  module purge || exit 10
  module load profile/deeplrn 2>/dev/null || exit 10
  module load cineca-ai/4.3.0 2>/dev/null || exit 10
  source "$WORK/venv_wearusfm/bin/activate" || exit 10
  export PYTHONDONTWRITEBYTECODE=1
  cd / || exit 10
  echo "voci di PYTHONPATH messe dal modulo: $(echo "${PYTHONPATH:-}" | tr ':' '\n' | grep -c .)"
  echo "-- PYTHONPATH=src (sostituito, come nel comando d'ingresso del protocollo e nel comando di O-B della review):"
  PYTHONPATH=src python3 -c 'import numpy; print("   numpy", numpy.__version__)' 2>&1 | tail -1 | sed 's/^/   /'
  echo "-- PYTHONPATH=src:\$PYTHONPATH (src anteposto):"
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -c 'import numpy, os; print("   numpy", numpy.__version__, "da", os.path.dirname(os.path.dirname(numpy.__file__)))' 2>&1 | tail -1 | sed 's/^/   /'
)
echo "uscita: $?"
date "+%H:%M:%S"
