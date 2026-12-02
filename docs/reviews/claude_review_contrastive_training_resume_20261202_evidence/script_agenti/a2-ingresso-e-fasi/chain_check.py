import sys, json, gzip, traceback
from pathlib import Path
C = Path(sys.argv[1]); RIC = Path(sys.argv[2])
sys.path.insert(0, str(C/"src")); sys.path.insert(0, str(C/"scripts"))
import contrastive_run as R, contrastive_prepare as P
T = C/"results/infra/contrastive_targets_20261118"
cal = T/"calibration_execution_20261121/calibration_report.json"
caldir = T/"calibration_execution_20261121/calibration"
cohort = T/"releases/benchmark_20261121/cohort/cohort.json"
print("source_digest", P.source_digest())
def tryit(name, f):
    try:
        r = f(); print("PASS", name)
        return r
    except Exception as e:
        print("FAIL", name, "->", type(e).__name__, e)
from contrastive_source_compat import validate_historical_evidence
audit = T/"audit_execution_20261120/audit.json.gz"
tryit("authenticate_calibration", lambda: P.authenticate_calibration(json.loads(cal.read_text()), caldir))
for f in sorted(RIC.glob("*.json")):
    tryit(f"validate_cohort {f.name}", lambda: R.validate_cohort(cohort, cal, caldir, f))
from contrastive_benchmark_readout import authenticate_preflight
pf = T/"readout_execution_20261121/preflight_readout.json.gz"
r = tryit("authenticate_preflight", lambda: authenticate_preflight(pf))
if r: print("preflight status", r.get("status"), r.get("failure_reasons"))
