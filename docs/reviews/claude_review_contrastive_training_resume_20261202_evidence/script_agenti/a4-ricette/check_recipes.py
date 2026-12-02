import sys, json, copy, hashlib, traceback
from pathlib import Path
C = Path(sys.argv[1]); RIC = Path(sys.argv[2])
sys.path.insert(0, str(C/"src")); sys.path.insert(0, str(C/"scripts"))
import contrastive_run as CR
import contrastive_prepare as CP
R = C/"results/infra/contrastive_targets_20261118"
calp = R/"calibration_execution_20261121/calibration_report.json"
rund = R/"calibration_execution_20261121/calibration"
cohp = R/"releases/benchmark_20261121/cohort/cohort.json"
receipt = CP._read(calp)
print("source_digest(candidate) =", CP.source_digest())
print("cohort source_sha256     =", CP._read(cohp)["source_sha256"])
for f in sorted(RIC.glob("*.json")):
    raw = CP._read(f)
    try:
        CR.validate_recipe(raw, "training", receipt, rund); print("validate_recipe OK", f.name)
    except Exception as e:
        print("validate_recipe FAIL", f.name, repr(e))
    # direct compare with calibrated_configs
    exp = CP.calibrated_configs(receipt, rund, raw["max_steps"])[raw["contrastive"]["arm"]]
    print("  raw == calibrated_configs:", raw == exp)
    try:
        CR.validate_cohort(cohp, calp, rund, f); print("  validate_cohort OK")
    except Exception as e:
        print("  validate_cohort FAIL", repr(e))
    # split_expected logic, bypassing the source pin
    cohort = CP._read(cohp)
    expected = CP.calibrated_configs(receipt, rund, cohort["endpoint"])
    se = copy.deepcopy(expected[raw["contrastive"]["arm"]]); se["max_steps"] = raw["max_steps"]; se["schedule"]["keep_checkpoints"] = [5000, 19618]
    print("  split_expected match:", raw == se)
    # cohort members equal expected 576?
    for arm, pin in cohort["configs"].items():
        cand = cohp.parent/pin["path"]
        assert CP._pin(cand, cohp.parent) == pin and CP._read(cand) == expected[arm], arm
print("cohort members == calibrated_configs(576): OK")
