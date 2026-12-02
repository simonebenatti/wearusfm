import sys, json
from pathlib import Path
C = Path(sys.argv[1]); sys.path.insert(0, str(C/"src")); sys.path.insert(0, str(C/"scripts"))
import contrastive_run as R, contrastive_prepare as P
T = Path(sys.argv[2])/"results/infra/contrastive_targets_20261118"
cal = json.loads((T/"calibration_execution_20261121/calibration_report.json").read_text())
print("tree", C.name, "source_digest", P.source_digest()[:12], "receipt source", cal.get("source_sha256","")[:12])
for f in sorted(Path(sys.argv[3]).glob("*.json")):
    try:
        R.validate_recipe(json.loads(f.read_text()), "training", cal, T/"calibration_execution_20261121/calibration"); print("PASS validate_recipe", f.name)
    except Exception as e: print("FAIL validate_recipe", f.name, "->", e)
