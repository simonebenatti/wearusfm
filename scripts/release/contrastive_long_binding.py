"""Bind the reviewed Git tree to Claude's independent release decision, offline on Leonardo."""
import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
AREA = Path("results/infra/contrastive_targets_20261118/training_release_20261203")
BINDING = AREA / "release_binding.json"
BUDGET = AREA.parent / "training_proposal_20261202/estimate.json"
REVIEW_PATH = "docs/reviews/claude_review_contrastive_long_release_20261203.md"
REVIEW_REF = "refs/remotes/origin/worktree-claude-training-engine"
BLOCK = re.compile(r"^```contrastive-long-release-review\n(.*?)\n```[ \t]*$", re.M | re.S)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def approved_block(root, candidate):
    if not re.fullmatch(r"[a-f0-9]{40}", candidate):
        raise ValueError("review requires a full candidate commit")
    return {"schema": "contrastive-long-release-review-v1", "verdict": "APPROVED_FOR_DEPLOY",
            "reviewed_commit": candidate,
            "decision_sha256": hashlib.sha256((root / AREA / "decisions.json").read_bytes()).hexdigest(),
            "budget_sha256": hashlib.sha256((root / BUDGET).read_bytes()).hexdigest()}


def object_id(kind, raw):
    return hashlib.sha1(f"{kind} {len(raw)}\0".encode() + raw).hexdigest()


def tree_child(raw, target, required_mode):
    pos = 0
    while pos < len(raw):
        stop = raw.index(b"\0", pos)
        mode, name = raw[pos:stop].split(b" ", 1)
        oid = raw[stop + 1:stop + 21]
        if len(oid) != 20:
            raise ValueError("truncated review tree")
        if name == target.encode():
            if mode != required_mode:
                raise ValueError("review path has wrong object type")
            return oid.hex()
        pos = stop + 21
    raise ValueError(f"review proof has no path component {target}")


def verify_proof(proof, sha, review_path=REVIEW_PATH):
    # Frozen compute checkouts need no remote reviewer branch. Reconstruct the content-addressed path.
    commit = base64.b64decode(proof["commit"], validate=True)
    if object_id("commit", commit) != sha:
        raise ValueError("review commit proof differs")
    tree = re.fullmatch(rb"tree ([0-9a-f]{40})", commit.splitlines()[0])
    components = review_path.split("/")
    if not tree or len(proof["trees"]) != len(components):
        raise ValueError("incomplete review tree proof")
    oid = tree[1].decode()
    for i, (part, encoded) in enumerate(zip(components, proof["trees"])):
        raw = base64.b64decode(encoded, validate=True)
        if object_id("tree", raw) != oid:
            raise ValueError("review tree proof differs")
        oid = tree_child(raw, part, b"100644" if i == len(components) - 1 else b"40000")
    text = proof["review"]
    if object_id("blob", text.encode()) != oid:
        raise ValueError("review text differs from review commit")
    return text


def verify_decision(root, candidate, record):
    review = record["review_commit"]
    if record["reviewed_commit"] != candidate or not re.fullmatch(r"[0-9a-f]{40}", review):
        raise ValueError("review binding identifies another candidate or review")
    text = verify_proof(record["proof"], review)
    blocks = BLOCK.findall(text)
    if len(blocks) != 1 or json.loads(blocks[0]) != approved_block(root, candidate):
        raise ValueError("expected exactly one matching, favorable release review")


def clean(root):
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("the release checkout must be clean")


def review_proof(root, review, review_path):
    ancestors = [p for p in Path(review_path).parents if str(p) != "."]
    trees = [review + "^{tree}", *(f"{review}:{p}" for p in reversed(ancestors))]
    encode = lambda b: base64.b64encode(b).decode("ascii")
    proof = {"commit": encode(git(root, "cat-file", "commit", review)),
             "trees": [encode(git(root, "cat-file", "tree", tree)) for tree in trees],
             "review": git(root, "show", f"{review}:{review_path}").decode("utf-8")}
    return proof


def bind(review, root=ROOT):
    if not re.fullmatch(r"[0-9a-f]{40}", review):
        raise ValueError("full Claude review SHA required")
    clean(root)
    if (root / BINDING).exists():
        raise ValueError("release binding already exists")
    git(root, "merge-base", "--is-ancestor", review, REVIEW_REF)
    candidate = git(root, "rev-parse", "HEAD").decode().strip()
    proof = review_proof(root, review, REVIEW_PATH)
    record = {"reviewed_commit": candidate, "review_commit": review, "proof": proof}
    verify_decision(root, candidate, record)
    with (root / BINDING).open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return record


def require_binding(root=ROOT):
    root = Path(root)
    path = root / BINDING
    if not path.is_file():
        raise ValueError("final Claude release review binding missing")
    clean(root)
    parents = git(root, "rev-list", "--parents", "-n", "1", "HEAD").decode().split()
    if len(parents) != 2:
        raise ValueError("binding requires an ordinary child of the reviewed commit")
    changed = git(root, "diff-tree", "--no-commit-id", "--name-status", "-r", "HEAD").decode().splitlines()
    if changed != ["A\t" + str(BINDING)]:
        raise ValueError("binding commit may only add the release binding")
    record = json.loads(path.read_bytes())
    verify_decision(root, parents[1], record)
    return {"review_commit": record["review_commit"], "reviewed_commit": record["reviewed_commit"],
            "deployment_commit": parents[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("describe")
    sub.add_parser("check")
    sub.add_parser("bind-review").add_argument("review_commit")
    args = parser.parse_args()
    if args.action == "describe":
        print("```contrastive-long-release-review")
        print(json.dumps(approved_block(ROOT, git(ROOT, "rev-parse", "HEAD").decode().strip()), indent=2))
        print("```")
    elif args.action == "bind-review":
        print(bind(args.review_commit)["review_commit"])
    else:
        print(json.dumps(require_binding(), indent=2))
