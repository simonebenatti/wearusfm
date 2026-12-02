"""Reproduce the six candidate recipes from the frozen RMS100/fast125 benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
COHORT_DIR = CAMPAIGN / "releases/benchmark_20261121/cohort"
COHORT_SHA256 = "2e611964c76c6f8e7622a89ecb407c1175ec31502e77b2a64d66efb5236b9c3a"
ENDPOINTS = (5000, 19618)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def candidate_files():
    raw_cohort = (COHORT_DIR / "cohort.json").read_bytes()
    if digest(raw_cohort) != COHORT_SHA256:
        raise ValueError("Frozen cohort index differs")
    cohort = json.loads(raw_cohort)
    files = {}
    for arm in ("C0", "CN", "CR"):
        pin = cohort["configs"][arm]
        source = (COHORT_DIR / pin["path"]).read_bytes()
        if digest(source) != pin["sha256"] or len(source) != pin["bytes"]:
            raise ValueError(f"{arm}: frozen recipe differs")
        cfg = json.loads(source)
        if (cfg["contrastive"]["arm"] != arm or cfg["max_steps"] != 576
                or cfg["schedule"]["keep_checkpoints"] != [544, *ENDPOINTS]):
            raise ValueError(f"{arm}: unexpected benchmark dose or checkpoint schedule")
        cfg["schedule"]["keep_checkpoints"] = list(ENDPOINTS)
        for endpoint in ENDPOINTS:
            cfg["max_steps"] = endpoint
            files[f"{arm}.{endpoint}.config.json"] = (json.dumps(cfg, indent=2, allow_nan=False) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="materialize the six checked recipes in a new directory")
    args = parser.parse_args()
    files = candidate_files()
    pins = {name: digest(raw) for name, raw in files.items()}
    plan = json.loads((HERE / "plan.json").read_bytes())
    if pins != plan["config_sha256"]:
        raise ValueError("Derived recipes differ from the review plan")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, raw in files.items():
            (args.out / name).write_bytes(raw)
    print(json.dumps({"config_sha256": pins, "training_approved": False}, indent=2))


if __name__ == "__main__":
    main()
