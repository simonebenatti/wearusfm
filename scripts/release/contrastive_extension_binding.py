"""Bind the 49,046 deployment to a reviewed commit and three real parent receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import contrastive_long_binding as original
from release.contrastive_extension_recipe import CAMPAIGN

AREA = Path("results/infra/contrastive_targets_20261118/extension_49046_20261216")
BINDING = AREA / "release_binding.json"
REVIEW = "docs/reviews/claude_review_contrastive_49046_20261216.md"
BLOCK = re.compile(r"^```contrastive-49046-review\n(.*?)\n```[ \t]*$", re.M | re.S)
PARENT_JOBS = {"C0": "67014911", "CN": "21714", "CR": "21716"}
PREVIOUS = {"deployment_commit": "08f9281177517a81c6564e59b2cdb7667507ebe6",
            "reviewed_commit": "d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545",
            "review_commit": "8e5514c07e532e36aac36e1d1719c75a97aa7630"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parent_pins(arm, raw):
    record = json.loads(raw)
    observations = record["observations"]
    if (record["arm"] != arm or record["endpoint"] != 19618 or record["cell"] != f"{arm}-19618"
            or record["status"] != "PASSED" or record["errors"] != [] or record["binding"] != PREVIOUS
            or record["slurm_job_id"] != PARENT_JOBS[arm] or observations["status"] != "PASSED"
            or observations["arm"] != arm or observations["endpoint"] != 19618
            or observations["O-A"]["status"] != "PASSED" or len(observations["O-C"]) != 4):
        raise ValueError(f"{arm}: historical parent not admitted")
    pins = {"receipt": digest(raw)}
    for name in ("checkpoint.pt", "summary.json", "release.json", "metrics.jsonl", "config.json"):
        item = record["files"][name]
        if not re.fullmatch("[a-f0-9]{64}", item["sha256"]) or type(item["bytes"]) is not int or item["bytes"] <= 0:
            raise ValueError(f"{arm}: invalid parent file {name}")
        pins[name] = item["sha256"]
    return pins


def collect(directory, root=ROOT):
    """Use exact archived bytes and an accounting extract. Never infer pending endpoints."""
    rows = (directory / "parents.sacct").read_text().splitlines()
    expected = [f"{job}|CONTRAST-LONG-{arm}-19618-20261203|COMPLETED|0:0" for arm, job in PARENT_JOBS.items()]
    if sorted(rows) != sorted(expected):
        raise ValueError("the three historical jobs must be COMPLETED 0:0")
    pins = {arm: parent_pins(arm, (directory / f"{arm}-19618.json").read_bytes()) for arm in PARENT_JOBS}
    if pins["C0"]["receipt"] != digest((root / AREA / "parents/C0-19618.json").read_bytes()):
        raise ValueError("C0 receipt differs from the planning snapshot")
    return pins


def block(root, candidate, pins):
    if not re.fullmatch("[a-f0-9]{40}", candidate) or set(pins) != set(PARENT_JOBS):
        raise ValueError("one candidate and all three parent pins required")
    for arm, values in pins.items():
        if (set(values) != {"receipt", "checkpoint.pt", "summary.json", "release.json", "metrics.jsonl", "config.json"}
                or any(not re.fullmatch("[a-f0-9]{64}", v) for v in values.values())):
            raise ValueError(f"incomplete parent pins: {arm}")
    return {"schema": "contrastive-49046-review-v1", "campaign": CAMPAIGN,
            "verdict": "APPROVED_FOR_DEPLOY", "reviewed_commit": candidate,
            "budget_sha256": digest((root / AREA / "estimate.json").read_bytes()),
            "inventory_sha256": digest((root / AREA / "inventory.json").read_bytes()),
            "parent_pins": pins}


def verify(root, candidate, record):
    review = record["review_commit"]
    if not re.fullmatch("[a-f0-9]{40}", review) or record["reviewed_commit"] != candidate:
        raise ValueError("extension review identifies another candidate")
    text = original.verify_proof(record["proof"], review, REVIEW)
    matches = BLOCK.findall(text)
    if len(matches) != 1 or json.loads(matches[0]) != block(root, candidate, record["parent_pins"]):
        raise ValueError("expected one matching Claude block for the reviewed extension and parents")


def bind(review, directory, root=ROOT):
    original.clean(root)
    if not re.fullmatch("[a-f0-9]{40}", review) or (root / BINDING).exists():
        raise ValueError("full Claude review SHA and unbound candidate required")
    original.git(root, "merge-base", "--is-ancestor", review, original.REVIEW_REF)
    candidate = original.git(root, "rev-parse", "HEAD").decode().strip()
    record = {"reviewed_commit": candidate, "review_commit": review, "parent_pins": collect(directory, root),
              "proof": original.review_proof(root, review, REVIEW)}
    verify(root, candidate, record)
    with (root / BINDING).open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def require_binding(root=ROOT):
    original.clean(root)
    if not (root / BINDING).is_file():
        raise ValueError("extension requires its own review and three authenticated parent receipts")
    history = original.git(root, "rev-list", "--parents", "-n", "1", "HEAD").decode().split()
    changes = original.git(root, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD").decode().splitlines()
    if len(history) != 2 or changes != ["A\t" + str(BINDING)]:
        raise ValueError("deploy must add only the extension binding to the reviewed candidate")
    record = json.loads((root / BINDING).read_bytes())
    verify(root, history[1], record)
    return {"deployment_commit": history[0], "reviewed_commit": history[1],
            "review_commit": record["review_commit"], "parent_pins": record["parent_pins"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("describe").add_argument("parents", type=Path)
    binding = sub.add_parser("bind-review")
    binding.add_argument("review_commit")
    binding.add_argument("parents", type=Path)
    args = parser.parse_args()
    if args.action == "check":
        print(json.dumps(require_binding(), indent=2))
    elif args.action == "describe":
        original.clean(ROOT)
        commit = original.git(ROOT, "rev-parse", "HEAD").decode().strip()
        decision = block(ROOT, commit, collect(args.parents))
        print("```contrastive-49046-review")
        print(json.dumps(decision, indent=2))
        print("```")
    else:
        bind(args.review_commit, args.parents)
        print(BINDING)
