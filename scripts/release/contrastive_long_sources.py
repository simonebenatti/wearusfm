"""Reproduce the source inventories for the signed 03/12 cohort, outside its trainer digest."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/infra/contrastive_targets_20261118/training_release_20261203/source_bridge.json"
OLD_COMMIT = "e05c05826daa9a6feda47f1f75742ea329c84f5f"
OLD_SOURCE = "40d39f568958004415763f9cc683f3be0b379d170b70c4d37588d1ddcec5cde0"
CANDIDATE_COMMIT = "4bef3160904bc2b48558fd17c77416634eb07c80"
CANDIDATE_SOURCE = "65b1e83eeaaf7e00a8cf569085525ac8611d0c6f33c26847e12a407d0c339f8b"
RELEASE_SOURCE = "ff722178f13e83a394d30143dac6fdb8b21a248b9305db281c581b020c2d1103"


def ordered_paths(paths):
    paths = [Path(p) for p in paths]
    return [p.as_posix() for p in (
        sorted(p for p in paths if p.is_relative_to("src/wearusfm") and p.suffix == ".py")
        + sorted(p for p in paths if p.parent == Path("scripts") and p.match("contrastive_*.py"))
        + sorted(p for p in paths if p.parent == Path("scripts/slurm") and p.match("contrastive*.sbatch"))
        + [Path("scripts/train_jepa.py"), Path("scripts/slurm/lib_code_dir.sh")])]


def live_files():
    files = list((ROOT / "src/wearusfm").rglob("*.py"))
    files.extend((ROOT / "scripts").glob("contrastive_*.py"))
    files.extend((ROOT / "scripts/slurm").glob("contrastive*.sbatch"))
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in ordered_paths(f.relative_to(ROOT) for f in files)}


def git_files(commit):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])
    names = git("ls-tree", "-r", "--name-only", commit, "src", "scripts").decode().splitlines()
    return {p: hashlib.sha256(git("show", f"{commit}:{p}")).hexdigest() for p in ordered_paths(names)}


def inventory(files):
    digest = hashlib.sha256()
    for path in ordered_paths(files):
        digest.update(path.encode() + b"\0" + bytes.fromhex(files[path]))
    return {"source_sha256": digest.hexdigest(), "files": files}


def delta(before, after):
    return {p: {"before": before.get(p), "after": after.get(p)}
            for p in sorted(before.keys() | after.keys()) if before.get(p) != after.get(p)}


def build():
    historical, candidate, live = git_files(OLD_COMMIT), git_files(CANDIDATE_COMMIT), live_files()
    report = {"schema": "contrastive-long-source-bridge-v1", "historical_commit": OLD_COMMIT,
              "candidate_commit": CANDIDATE_COMMIT, "historical": inventory(historical),
              "candidate": inventory(candidate), "release": inventory(live),
              "historical_to_candidate": delta(historical, candidate),
              "candidate_to_release": delta(candidate, live), "historical_to_release": delta(historical, live)}
    if report["historical"]["source_sha256"] != OLD_SOURCE or report["candidate"]["source_sha256"] != CANDIDATE_SOURCE:
        raise ValueError("unexpected historical or candidate source inventory")
    return report


def verify(expected_digest):
    report = json.loads(MANIFEST.read_bytes())
    old, candidate, live = (report[key]["files"] for key in ("historical", "candidate", "release"))
    expected = {"schema": "contrastive-long-source-bridge-v1", "historical_commit": OLD_COMMIT,
                "candidate_commit": CANDIDATE_COMMIT, "historical": inventory(old), "candidate": inventory(candidate),
                "release": inventory(live_files()), "historical_to_candidate": delta(old, candidate),
                "candidate_to_release": delta(candidate, live), "historical_to_release": delta(old, live)}
    if (expected != report or expected["historical"]["source_sha256"] != OLD_SOURCE
            or expected["candidate"]["source_sha256"] != CANDIDATE_SOURCE
            or expected["release"]["source_sha256"] != RELEASE_SOURCE or RELEASE_SOURCE != expected_digest):
        raise ValueError("contrastive-long source bridge inventory differs from the frozen pair")


if __name__ == "__main__":
    MANIFEST.write_text(json.dumps(build(), indent=2) + "\n")
