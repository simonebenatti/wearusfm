"""One reviewed, append-only replacement for 110748. Does not submit jobs."""
import argparse
import json
from pathlib import Path
import re
import runpy
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import contrastive_extension_jobs as base
from release import contrastive_long_binding as proof
from release.contrastive_long_jobs import identity, read, write

AREA = Path("results/infra/contrastive_targets_20261118/c0_recovery_20261226")
CAMPAIGN = "contrastive-c0-recovery-20261226"
CELL = "C0-39237"
OPERATOR = "gpt"
BINDING = AREA / "release_binding.json"
REVIEW = "docs/reviews/claude_review_contrastive_c0_recovery_20261226.md"
BLOCK = re.compile(r"^```contrastive-c0-recovery-review\n(.*?)\n```[ \t]*$", re.M | re.S)
TRAINER = "3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151"
OLD_DEPLOY = "a63d9e275a8ae9eea401e062717b4d06e14d7896"
ORIGINAL = "afb5457fa46322292fa03aadd1d190acefc633ae48ad782127b74c4866df70cd"
FAILURE = "e5bb76049f0e96737e2c5b972e629306315144ab435bb427f25d148c397efc29"
EXTRA = ("scripts/release/c0_review.py", "scripts/release/c0_recovery.py", "scripts/slurm/c0_recovery.sbatch",
         "docs/decisioni.md", str(AREA / "estimate.py"), str(AREA / "estimate.json"),
         str(AREA / "incident.json"), str(AREA / "original_binding.json"))


def evidence(root=ROOT):
    folder = root / AREA
    if (identity(folder / "original_binding.json")["sha256"] != ORIGINAL
            or identity(folder / "incident.json")["sha256"] != FAILURE):
        raise ValueError("wrong original binding or failed attempt")
    record = read(folder / "original_binding.json")
    base.binding.verify(root, record["reviewed_commit"], record)
    info = read(folder / "incident.json")
    if info["binding"] != OLD_DEPLOY or info["job"] != "110748" or info["status"] != "FAILED_REQUIRES_REVIEW":
        raise ValueError("failed attempt is not a training parent")
    return record["parent_pins"]["C0"], info


def budget(root=ROOT):
    folder = root / AREA
    value = read(folder / "estimate.json")
    if (value != runpy.run_path(str(folder / "estimate.py"))["estimate"]()
            or value["scope"] != CAMPAIGN or set(value["cells"]) != {CELL}
            or value["requested"] != {"gpu_h": 76.666667, "core_h": 613.6}
            or value["cells"][CELL]["wall_s"] != 69000 or value["checkout"]["wall_s"] != 240):
        raise ValueError("only one 69,000s replacement plus one 240s checkout")
    return value


def inventory(observed=None):
    observed = base.inventory() if observed is None else observed
    if identity(base.INVENTORY)["sha256"] != "8ac57c576c6d0dcf01005b27f9d010afb1946aadbd3b4607ef63288b2654c861":
        raise ValueError("original inventory changed")
    old = read(base.INVENTORY)
    changed = {k for k in old["controls"].keys() | observed["controls"].keys()
               if old["controls"].get(k) != observed["controls"].get(k)}
    allowed = {"scripts/release/contrastive_extension_jobs.py", "scripts/release/contrastive_c0_inputs.py",
               "scripts/release/contrastive_c0_monitor.py"}
    if (changed != allowed or observed != {**old, "controls": observed["controls"]}
            or observed["current"]["source_sha256"] != TRAINER):
        raise ValueError("different scientific sources, recipe or unrelated control")
    return {"extension": observed, "replacement": {p: identity(ROOT / p) for p in EXTRA}}


def check_inventory(observed=None):
    if inventory(observed) != read(ROOT / AREA / "inventory.json"):
        raise ValueError("replacement inventory changed")


def block(root, candidate):
    if not re.fullmatch("[0-9a-f]{40}", candidate):
        raise ValueError("expected full candidate SHA")
    pins, info = evidence(root)
    return {"schema": "contrastive-c0-recovery-v1", "campaign": CAMPAIGN, "operator": OPERATOR,
            "verdict": "APPROVED_FOR_DEPLOY", "reviewed_commit": candidate,
            "cell": CELL, "parent_job": "67014911", "parent_pins": pins,
            "failed_job": info["job"], "failed_receipt_sha256": info["phase_receipt_sha256"],
            "training_sha256": TRAINER, "decision_sha256": identity(root / "docs/decisioni.md")["sha256"],
            "budget_sha256": identity(root / AREA / "estimate.json")["sha256"],
            "inventory_sha256": identity(root / AREA / "inventory.json")["sha256"]}


def verify(root, candidate, record):
    review = record["review_commit"]
    if not re.fullmatch("[0-9a-f]{40}", review) or record["reviewed_commit"] != candidate:
        raise ValueError("wrong recovery candidate or review")
    blocks = BLOCK.findall(proof.verify_proof(record["proof"], review, REVIEW))
    expected = block(root, candidate)
    if len(blocks) != 1 or json.loads(blocks[0]) != expected:
        raise ValueError("one favorable Claude block matching this C0 replacement required")
    return expected


def bind(review, root=ROOT):
    proof.clean(root)
    if not re.fullmatch("[0-9a-f]{40}", review) or (root / BINDING).exists():
        raise ValueError("full review SHA and unbound candidate required")
    # Both are Claude's established review branches for this line. The proof
    # must still cover this exact replacement, not the failed deployment.
    refs = (proof.REVIEW_REF, "refs/remotes/origin/claude/scaling-49046-ops-20261123")
    if not any(subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", review, ref],
                              stderr=subprocess.DEVNULL).returncode == 0 for ref in refs):
        raise ValueError("review not published on a Claude review branch")
    candidate = proof.git(root, "rev-parse", "HEAD").decode().strip()
    record = {"reviewed_commit": candidate, "review_commit": review,
              "proof": proof.review_proof(root, review, REVIEW)}
    verify(root, candidate, record)
    write(root / BINDING, record)


def require_binding(root=ROOT):
    proof.clean(root)
    commits = proof.git(root, "rev-list", "--parents", "-n", "1", "HEAD").decode().split()
    changes = proof.git(root, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD").decode().splitlines()
    if len(commits) != 2 or changes != ["A\t" + str(BINDING)]:
        raise ValueError("REVIEW_REQUIRED: deployment may only add the C0 review binding")
    record = read(root / BINDING)
    expected = verify(root, commits[1], record)
    return {"deployment_commit": commits[0], "reviewed_commit": commits[1],
            "review_commit": record["review_commit"], "parent_pins": {"C0": expected["parent_pins"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("describe")
    sub.add_parser("check")
    sub.add_parser("bind-review").add_argument("review_commit")
    args = parser.parse_args()
    check_inventory()
    budget()
    if args.action == "check":
        print(json.dumps(require_binding(), indent=2))
    elif args.action == "bind-review":
        bind(args.review_commit)
        print(BINDING)
    else:
        proof.clean(ROOT)
        if (ROOT / BINDING).exists():
            raise ValueError("review the candidate before binding")
        print("```contrastive-c0-recovery-review")
        print(json.dumps(block(ROOT, proof.git(ROOT, "rev-parse", "HEAD").decode().strip()), indent=2))
        print("```")
