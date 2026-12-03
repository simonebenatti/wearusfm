import base64
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import contrastive_long_binding as binding


def git(root, *args):
    return binding.git(root, *args).decode().strip()


@pytest.fixture
def history(tmp_path):
    """Two genuine Git histories and an offline deployment branch; no remote or cluster."""
    root = tmp_path
    git(root, "init", "-q", "-b", "science")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    for path in (binding.AREA / "decisions.json", binding.BUDGET):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("{}")
    git(root, "add", ".")
    git(root, "commit", "-qm", "candidate")
    candidate = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-qb", "claude")
    file = root / binding.REVIEW_PATH
    file.parent.mkdir(parents=True)
    block = binding.approved_block(root, candidate)
    file.write_text("Review\n```contrastive-long-release-review\n" + json.dumps(block) + "\n```\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "independent release review")
    reviewer = git(root, "rev-parse", "HEAD")
    git(root, "update-ref", binding.REVIEW_REF, reviewer)
    git(root, "checkout", "-q", "science")
    return root, candidate, reviewer


def test_offline_deployment_and_parent_binding(history):
    root, candidate, reviewer = history
    with pytest.raises(ValueError, match="missing"):
        binding.require_binding(root)
    binding.bind(reviewer, root)
    git(root, "add", str(binding.BINDING))
    git(root, "commit", "-qm", "binding only")
    git(root, "update-ref", "-d", binding.REVIEW_REF)
    result = binding.require_binding(root)
    assert result == {"reviewed_commit": candidate, "review_commit": reviewer, "deployment_commit": git(root, "rev-parse", "HEAD")}
    (root / "unexpected.py").touch()
    with pytest.raises(ValueError, match="clean"):
        binding.require_binding(root)
    git(root, "add", ".")
    git(root, "commit", "-qm", "unreviewed change")
    with pytest.raises(ValueError, match="only add"):
        binding.require_binding(root)


@pytest.mark.parametrize("kind", ["commit", "trees", "review", "reviewed_commit"])
def test_rejects_replaced_proof(history, kind):
    root, candidate, reviewer = history
    record = binding.bind(reviewer, root)
    if kind == "reviewed_commit":
        record[kind] = "4" * 40
    elif kind == "review":
        record["proof"][kind] += "wrong"
    elif kind == "trees":
        record["proof"][kind][-1] = base64.b64encode(b"wrong").decode()
    else:
        record["proof"][kind] = base64.b64encode(b"wrong").decode()
    with pytest.raises(ValueError):
        binding.verify_decision(root, candidate, record)


def test_requires_authorship_ref_and_signed_bounds(history):
    root, candidate, reviewer = history
    git(root, "update-ref", binding.REVIEW_REF, candidate)
    with pytest.raises(subprocess.CalledProcessError):
        binding.bind(reviewer, root)
    git(root, "update-ref", binding.REVIEW_REF, reviewer)
    record = binding.bind(reviewer, root)
    (root / binding.BUDGET).write_text("different budget")
    with pytest.raises(ValueError, match="matching"):
        binding.verify_decision(root, candidate, record)
