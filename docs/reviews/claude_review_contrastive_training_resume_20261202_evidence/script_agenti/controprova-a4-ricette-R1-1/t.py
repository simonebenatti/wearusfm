import sys, traceback
from pathlib import Path
C=Path(sys.argv[1]); RIC=Path(sys.argv[2])
sys.path[:0]=[str(C/"src"),str(C/"scripts")]
import contrastive_run as CR, contrastive_prepare as CP
R=C/"results/infra/contrastive_targets_20261118"
calp=R/"calibration_execution_20261121/calibration_report.json"; rund=R/"calibration_execution_20261121/calibration"
cohp=R/"releases/benchmark_20261121/cohort/cohort.json"
rec=CP._read(calp)
print("digest",CP.source_digest()[:12],"cal prov",rec.get("source_sha256","?")[:12] if isinstance(rec.get("source_sha256"),str) else None)
for f in sorted(RIC.glob("*.json")):
    raw=CP._read(f)
    for name,fn in (("recipe",lambda: CR.validate_recipe(raw,"training",rec,rund)),("cohort",lambda: CR.validate_cohort(cohp,calp,rund,f))):
        try: fn(); print(f.name,name,"OK")
        except Exception as e:
            tb=traceback.extract_tb(e.__traceback__); print(f.name,name,"FAIL",repr(e)[:110],"|",[(Path(t.filename).name,t.lineno) for t in tb][-4:])
