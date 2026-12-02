import sys
from pathlib import Path
C = Path(sys.argv[1]); RIC = Path(sys.argv[2])
sys.path.insert(0, str(C/"src")); sys.path.insert(0, str(C/"scripts"))
import contrastive_run as CR, contrastive_prepare as CP
R = C/"results/infra/contrastive_targets_20261118"
calp = R/"calibration_execution_20261121/calibration_report.json"; rund = R/"calibration_execution_20261121/calibration"
cohp = R/"releases/benchmark_20261121/cohort/cohort.json"
receipt = CP._read(calp)
f = RIC/"CN.5000.config.json"
try: CR.validate_cohort(cohp, calp, rund, f)
except Exception as e: print("unpatched validate_cohort:", repr(e))
# ONLY in memory: skip calibration authentication to see the next gate
CP.authenticate_calibration = lambda r, d: r
CR.authenticate_calibration = CP.authenticate_calibration
for f in sorted(RIC.glob("*.json")):
    raw = CP._read(f)
    try: CR.validate_recipe(raw, "training", receipt, rund); r1 = "OK"
    except Exception as e: r1 = repr(e)
    try: CR.validate_cohort(cohp, calp, rund, f); r2 = "OK"
    except Exception as e: r2 = repr(e)
    print(f.name, "| validate_recipe(auth skipped):", r1, "| validate_cohort(auth skipped):", r2)
