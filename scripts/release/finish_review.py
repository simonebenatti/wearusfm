"""Review and immutable provenance of the five remaining 30M continuations."""
import argparse
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import c0_review as recovery
from release import contrastive_extension_jobs as base
from release import contrastive_long_binding as proof
from release.contrastive_long_jobs import identity, read, write

AREA = Path("results/infra/contrastive_targets_20261118/finish_49046_20261229")
BINDING = AREA / "release_binding.json"
REVIEW = "docs/reviews/claude_review_contrastive_finish_49046_20261229.md"
TAG = "contrastive-finish-49046-review"
BLOCK = re.compile(r"^```" + TAG + r"\n(.*?)\n```[ \t]*$", re.M | re.S)
CAMPAIGN = "contrastive-finish-20261229"
OPERATOR = "gpt"
LEAD = "C0-49046"
CELLS = {name: base.CELLS[name] for name in
         (LEAD, "CN-39237", "CR-39237", "CN-49046", "CR-49046")}
REC_JOB = "474339"
REC_ID = "CONTRAST-REC-C0-39237-20261226"
REC_DEPLOY = "a18fe524e3d2d3c41497c6055db9ae61dbd884b5"
REC_REVIEW = "e0b93111ddb23f11191ba0d61e37b3a937cdebf9"
REC_BASE = "4ef65e40bed8e9edf4e8c453d82892a9fae5e28a"
REC_PHASE = "8cf9618ff3eb364c9ce070ba65eda66814d91b7adb73e29ff038888eaef56ea6"
REC_CP = "90d1237b8ddfbfd51eece3f3f281436eaf1f3bd2d94d6a9920741b1550127805"
REC_INVENTORY = "d6a344123506d0432a5fe63032077810704fcbab4ab8ed24522a5a96f6bce245"
HEADER_DIGEST = "3786138ba483e1c52a36f213aeff7f69b454c61a6b50e434d69d41d4520f561f"
LAUNCHER = "scripts/slurm/finish_49046.sbatch"
EXTRA = (LAUNCHER, "scripts/release/finish_review.py", "scripts/release/finish_49046.py",
         "scripts/release/finish_submit.py", "scripts/slurm/lib_code_dir.sh",
         "docs/decisioni.md", "docs/contrastive_finish_49046_20261229.md",
         "docs/contrastive_finish_storage_20261229.md", str(AREA / "estimate.json"), str(AREA / "estimate.py"),
         *(str(AREA / "parents" / f) for f in ("C0-39237.json", "C0-19619.json", "recovery_binding.json")))


def evidence(root=ROOT):
    """Authenticate historical reviews without trying to redeploy their checkouts."""
    parents = root / AREA / "parents"
    c0, _ = recovery.evidence(root)
    pins = read(root / recovery.AREA / "original_binding.json")["parent_pins"]
    bound = read(parents / "recovery_binding.json")
    text = proof.verify_proof(bound["proof"], REC_REVIEW, recovery.REVIEW)
    blocks = recovery.BLOCK.findall(text)
    if (len(blocks) != 1 or bound["review_commit"] != REC_REVIEW or bound["reviewed_commit"] != REC_BASE
            or identity(parents / "recovery_binding.json")["sha256"] !=
            "01f725250bf1e9758fb82aa1a91d5a43e5a3283f33f02a139fc3e669d210c9f3"):
        raise ValueError("unrecognized historical C0 review")
    approved = json.loads(blocks[0])
    if (approved["verdict"], approved["reviewed_commit"], approved["parent_pins"], approved["training_sha256"],
            approved["inventory_sha256"]) != ("APPROVED_FOR_DEPLOY", REC_BASE, c0, recovery.TRAINER, REC_INVENTORY):
        raise ValueError("historical C0 review does not cover this parent")
    receipt = parents / "C0-39237.json"
    rec = read(receipt)
    first = parents / "C0-19619.json"
    files = rec["files"]
    expected = dict(deployment_commit=REC_DEPLOY, review_commit=REC_REVIEW, reviewed_commit=REC_BASE,
                    parent_pins={"C0": c0})
    if (identity(receipt)["sha256"] != REC_PHASE or rec["binding"] != expected
            or rec["slurm_job_id"] != REC_JOB or rec["status"] != "PASSED" or rec["errors"]
            or rec["observations"]["status"] != "PASSED" or len(files) != 39
            or files["checkpoint.pt"]["sha256"] != REC_CP
            or files["checkpoint.pt"] != files[base.SNAPSHOT[39237]]
            or identity(first) != files["first_update.json"] or read(first)["update"] != 19619
            or read(first)["status"] != "FIRST_UPDATE_VERIFIED"):
        raise ValueError("C0 must be the successful 474339 and its own first update")
    return pins


def budget():
    folder = ROOT / AREA
    data = read(folder / "estimate.json")
    if (data != runpy.run_path(str(folder / "estimate.py"))["estimate"]()
            or data["scope"] != CAMPAIGN or set(data["cells"]) != set(CELLS)
            or data["checkout"]["wall_s"] != 240
            or data["checkout"]["deadline"] != "2027-01-03T23:30:00"
            or any(v["wall_s"] != base.allocation(k) or v["trainer_limit_s"] != v["wall_s"] - 300
                   or v["deadline"] != ("2027-01-04T23:30:00" if CELLS[k][1] == 39237
                                        else "2027-01-05T23:30:00") for k, v in data["cells"].items())
            or data["requested"] != {"gpu_h": 151, "core_h": 1208.266667}):
        raise ValueError("not the approved five-cell allocation")
    return data


def inventory(observed=None):
    original = ROOT / recovery.AREA / "inventory.json"
    if identity(original)["sha256"] != REC_INVENTORY:
        raise ValueError("modified recovery inventory")
    before = read(original)
    current = recovery.inventory(observed)
    changed = {key for key, pin in current["extension"]["controls"].items()
               if pin != before["extension"]["controls"].get(key)}
    allowed = {"scripts/release/contrastive_extension_jobs.py", "scripts/release/contrastive_c0_inputs.py",
               "scripts/release/contrastive_c0_monitor.py"}
    if (changed != allowed or current["extension"] != {**before["extension"], "controls": current["extension"]["controls"]}
            or current["replacement"] != {**before["replacement"], "docs/decisioni.md": identity(ROOT / "docs/decisioni.md")}):
        raise ValueError("training, recipes or unrelated recovery files changed")
    return {**current, "finish": {key: identity(ROOT / key) for key in EXTRA}}


def check_inventory(observed=None):
    if inventory(observed) != read(ROOT / AREA / "inventory.json"):
        raise ValueError("finish package changed")


def block(root, candidate):
    if not re.fullmatch("[0-9a-f]{40}", candidate):
        raise ValueError("full candidate SHA required")
    return dict(schema="contrastive-finish-49046-v1", campaign=CAMPAIGN, operator=OPERATOR,
                verdict="APPROVED_FOR_DEPLOY", reviewed_commit=candidate, cells=list(CELLS),
                training_sha256=recovery.TRAINER, parent_pins=evidence(root),
                c0_recovery=dict(deployment=REC_DEPLOY, job=REC_JOB, receipt=REC_PHASE, checkpoint=REC_CP),
                inventory_sha256=identity(root / AREA / "inventory.json")["sha256"],
                decision_sha256=identity(root / "docs/decisioni.md")["sha256"],
                budget_sha256=identity(root / AREA / "estimate.json")["sha256"])


def verify(root, candidate, record):
    review = record["review_commit"]
    if not re.fullmatch("[a-f0-9]{40}", review) or record["reviewed_commit"] != candidate:
        raise ValueError("wrong finish review commit")
    matches = BLOCK.findall(proof.verify_proof(record["proof"], review, REVIEW))
    expected = block(root, candidate)
    if len(matches) != 1 or json.loads(matches[0]) != expected:
        raise ValueError("expected one favorable review of these five continuations")
    return expected


def bind(review, root=ROOT):
    proof.clean(root)
    if not re.fullmatch("[a-f0-9]{40}", review) or (root / BINDING).exists():
        raise ValueError("expected a full SHA and an unbound finish candidate")
    refs = (proof.REVIEW_REF, "refs/remotes/origin/claude/scaling-49046-ops-20261123")
    if not any(subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", review, ref],
                              stderr=subprocess.DEVNULL).returncode == 0 for ref in refs):
        raise ValueError("review not published on a Claude review branch")
    candidate = proof.git(root, "rev-parse", "HEAD").decode().strip()
    record = dict(reviewed_commit=candidate, review_commit=review, proof=proof.review_proof(root, review, REVIEW))
    verify(root, candidate, record)
    write(root / BINDING, record)


def require_binding(root=ROOT):
    proof.clean(root)
    history = proof.git(root, "rev-list", "--parents", "-n", "1", "HEAD").decode().split()
    changes = proof.git(root, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD").decode().splitlines()
    if len(history) != 2 or changes != ["A\t" + str(BINDING)]:
        raise ValueError("REVIEW_REQUIRED: deploy must only add the five-cell binding")
    record = read(root / BINDING)
    expected = verify(root, history[1], record)
    return dict(deployment_commit=history[0], reviewed_commit=history[1], review_commit=record["review_commit"],
                parent_pins=expected["parent_pins"])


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
            raise ValueError("bound checkout")
        print("```" + TAG)
        print(json.dumps(block(ROOT, proof.git(ROOT, "rev-parse", "HEAD").decode().strip()), indent=2))
        print("```")
