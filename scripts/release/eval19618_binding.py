"""One approval, three exact 19,618 parents, no dependence on any later continuation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import contrastive_long_binding as gitproof
from release.eval19618_plan import ARMS, AREA, CAMPAIGN, PLAN, sha, verify

REVIEW = "docs/reviews/claude_review_contrastive_eval19618_20261216.md"
BLOCK = re.compile(r"^```contrastive-eval19618-review\n(.*?)\n```[ \t]*$", re.M | re.S)
BINDING = AREA / "release_binding.json"
PREVIOUS = {"deployment_commit": "08f9281177517a81c6564e59b2cdb7667507ebe6",
            "reviewed_commit": "d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545",
            "review_commit": "8e5514c07e532e36aac36e1d1719c75a97aa7630"}
JOBS = {5000: {"C0": "66101775", "CN": "66101777", "CR": "66101801"},
        19618: {"C0": "67014911", "CN": "21714", "CR": "21716"}}
OBSERVED = {
    "C0-5000": "fe55dc9e2502a856cfc2830e40e2a041da3bb79989c16ee6523c902ac3635e6a",
    "CN-5000": "364a496a0eadeb609e350b50c6f712ead712dcb5f69c0651f669fa384c4b685c",
    "CR-5000": "65801cd04f8da42d67cc057b7312d1c9b4278b3ddf3fb47048f05928169b939e",
    "C0-19618": "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168",
}


def parent_pin(arm, step, raw):
    name = f"{arm}-{step}"
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    obs = data["observations"]
    if (digest != OBSERVED.get(name, digest) or data["cell"] != name or data["arm"] != arm
            or data["slurm_job_id"] != JOBS[step][arm] or data["endpoint"] != step
            or data["binding"] != PREVIOUS or data["status"] != "PASSED" or data["errors"] != []
            or obs["status"] != "PASSED" or obs["endpoint"] != step or obs["arm"] != arm
            or obs["O-A"]["status"] != "PASSED" or len(obs["profiles"]) != 4
            or (step == 5000 and not obs["O-B"]) or (step == 19618 and len(obs["O-C"]) != 4)):
        raise ValueError(f"G-1: invalid archive receipt for {name}")
    result = {"receipt": digest}
    for path in ("checkpoint.pt", "summary.json", "config.json", "metrics.jsonl", "release.json"):
        rec = data["files"][path]
        if (type(rec["bytes"]) is not int or rec["bytes"] <= 0 or
                not re.fullmatch("[a-f0-9]{64}", rec["sha256"])):
            raise ValueError(f"G-1: invalid file pin for {name}/{path}")
        result[path] = rec["sha256"]
    return result


def accounting_line(arm, step):
    return f"{JOBS[step][arm]}|CONTRAST-LONG-{arm}-{step}-20261203|COMPLETED|0:0"


def collect(directory):
    rows = (directory / "parents.sacct").read_text().splitlines()
    if sorted(rows) != sorted(accounting_line(a, 19618) for a in ARMS):
        raise ValueError("G-1 requires all three completed jobs, no substitutions")
    return {a: parent_pin(a, 19618, (directory / f"{a}-19618.json").read_bytes()) for a in ARMS}


def block(root, candidate, parents):
    if (not re.fullmatch("[0-9a-f]{40}", candidate) or set(parents) != set(ARMS)
            or len({p["checkpoint.pt"] for p in parents.values()}) != 3):
        raise ValueError("expected three distinct checkpoints and an exact candidate commit")
    for arm, pins in parents.items():
        if (set(pins) != {"receipt", "checkpoint.pt", "summary.json", "config.json", "metrics.jsonl", "release.json"}
                or any(not re.fullmatch("[a-f0-9]{64}", h) for h in pins.values())
                or pins["receipt"] != OBSERVED.get(f"{arm}-19618", pins["receipt"])):
            raise ValueError("incomplete or conflicting parent hashes")
    return {"schema": "contrastive-eval19618-review-v1", "campaign": CAMPAIGN,
            "verdict": "APPROVED_FOR_DEPLOY", "candidate": candidate,
            "plan_sha256": sha(root / PLAN), "parents": parents}


def validate(root, candidate, record):
    review = record["review_commit"]
    if not re.fullmatch("[a-f0-9]{40}", review):
        raise ValueError("exact review commit required")
    text = gitproof.verify_proof(record["proof"], review, REVIEW)
    matches = BLOCK.findall(text)
    if len(matches) != 1 or json.loads(matches[0]) != block(root, candidate, record["parents"]):
        raise ValueError("require a unique matching review for this candidate, plan and parents")


def bind(review, parents, root=ROOT):
    gitproof.clean(root)
    verify(root)
    if not re.fullmatch("[a-f0-9]{40}", review) or (root / BINDING).exists():
        raise ValueError("unbound candidate and full review SHA required")
    gitproof.git(root, "merge-base", "--is-ancestor", review, gitproof.REVIEW_REF)
    candidate = gitproof.git(root, "rev-parse", "HEAD").decode().strip()
    record = {"review_commit": review, "parents": collect(parents),
              "proof": gitproof.review_proof(root, review, REVIEW)}
    validate(root, candidate, record)
    with (root / BINDING).open("x") as stream:
        stream.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def require_binding(root=ROOT):
    gitproof.clean(root)
    verify(root)
    history = gitproof.git(root, "rev-list", "--parents", "-n", "1", "HEAD").decode().split()
    changes = gitproof.git(root, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD").decode().splitlines()
    if len(history) != 2 or changes != ["A\t" + str(BINDING)]:
        raise ValueError("REVIEW_REQUIRED: deployment must only add the independent evaluation binding")
    record = json.loads((root / BINDING).read_bytes())
    validate(root, history[1], record)
    return {"deployment": history[0], "candidate": history[1], "review_commit": record["review_commit"],
            "plan_sha256": sha(root / PLAN), "parents": record["parents"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("describe").add_argument("parents", type=Path)
    p = sub.add_parser("bind-review")
    p.add_argument("review_commit")
    p.add_argument("parents", type=Path)
    args = parser.parse_args()
    if args.action == "check":
        print(json.dumps(require_binding(), indent=2))
    elif args.action == "describe":
        gitproof.clean(ROOT)
        verify(ROOT)
        candidate = gitproof.git(ROOT, "rev-parse", "HEAD").decode().strip()
        decision = block(ROOT, candidate, collect(args.parents))
        print("```contrastive-eval19618-review")
        print(json.dumps(decision, indent=2))
        print("```")
    else:
        bind(args.review_commit, args.parents)
        print(BINDING)
