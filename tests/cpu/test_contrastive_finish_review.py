"""Offline proofs for the five cells, including both historical Git reviews."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import finish_review as f
from release.contrastive_long_binding import git


RECOVERY = f.AREA / "parents"
OLD = f.recovery.AREA / "original_binding.json"
PREVIOUS = f.base.binding.AREA
OTHER_SHA = "1" * 40


@pytest.fixture
def tree(tmp_path):
    """Only historical evidence is byte-for-byte real. Git history lives in tmp."""
    paths = [OLD, f.recovery.AREA / "incident.json", PREVIOUS / "estimate.json", PREVIOUS / "inventory.json",
             RECOVERY / "C0-39237.json", RECOVERY / "C0-19619.json", RECOVERY / "recovery_binding.json",
             f.AREA / "estimate.json"]
    for path in paths:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f.ROOT / path, tmp_path / path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/decisioni.md").write_text("fixture decision\n")
    # The fixture tree has no trainer files. Sign a local inventory distinct
    # from the real one so none of these proofs can bind the production tree.
    f.write(tmp_path / f.AREA / "inventory.json", {"test_fixture": True})
    return tmp_path


def test_two_historical_proofs_and_exact_recovered_parent(tree):
    pins = f.evidence(tree)
    assert pins == f.evidence() == f.read(tree / OLD)["parent_pins"]
    assert set(pins) == {"C0", "CN", "CR"}
    assert len({p["checkpoint.pt"] for p in pins.values()}) == 3
    receipt = f.read(tree / RECOVERY / "C0-39237.json")
    first = f.read(tree / RECOVERY / "C0-19619.json")
    assert receipt["slurm_job_id"] == first["slurm_job_id"] == "474339"
    assert receipt["binding"]["deployment_commit"] == first["deployment_commit"] == f.REC_DEPLOY
    assert receipt["binding"]["parent_pins"] == {"C0": pins["C0"]}
    assert first["prefix_sha256"] == pins["C0"]["metrics.jsonl"]
    assert first["O-A"]["updates"] == [5000, 5001, 19619]
    assert first["O-C"] == receipt["observations"]["O-C"]
    assert first["profiles"] == receipt["observations"]["profiles"]
    assert f.identity(tree / RECOVERY / "C0-39237.json")["sha256"] == f.REC_PHASE
    assert f.identity(tree / RECOVERY / "C0-19619.json") == receipt["files"]["first_update.json"]
    assert receipt["files"]["checkpoint.pt"]["sha256"] == f.REC_CP
    assert f.REC_CP != f.read(tree / f.recovery.AREA / "incident.json")["files"]["checkpoint.pt"]["sha256"]


@pytest.mark.parametrize("file,reason", [
    (OLD, "original binding"),
    (PREVIOUS / "estimate.json", "matching Claude"),
    (PREVIOUS / "inventory.json", "matching Claude"),
    (f.recovery.AREA / "incident.json", "original binding"),
    (RECOVERY / "recovery_binding.json", "historical C0 review"),
    (RECOVERY / "C0-39237.json", "successful 474339"),
    (RECOVERY / "C0-19619.json", "successful 474339"),
])
def test_reject_reencoded_historical_evidence(tree, file, reason):
    path = tree / file
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=reason):
        f.evidence(tree)


@pytest.mark.parametrize("defect", ["job", "deploy", "checkpoint", "snapshot", "failed", "error", "first",
                                    "update", "wrong_observation", "file_count", "different_parent"])
def test_recovery_guards_even_if_outer_hash_updated(tree, monkeypatch, defect):
    path = tree / RECOVERY / "C0-39237.json"
    rec = f.read(path)
    if defect == "job":
        rec["slurm_job_id"] = "110748"
    elif defect == "deploy":
        rec["binding"]["deployment_commit"] = f.recovery.OLD_DEPLOY
    elif defect == "checkpoint":
        wrong = f.read(tree / f.recovery.AREA / "incident.json")["files"]["checkpoint.pt"]
        rec["files"]["checkpoint.pt"] = rec["files"]["checkpoint_predecay.pt"] = wrong
    elif defect == "snapshot":
        rec["files"]["checkpoint_predecay.pt"]["bytes"] += 1
    elif defect == "failed":
        rec["status"] = "FAILED_REQUIRES_REVIEW"
    elif defect == "error":
        rec["errors"] = ["bad archive"]
    elif defect in ("first", "update"):
        proof_path = tree / RECOVERY / "C0-19619.json"
        entry = f.read(proof_path)
        if defect == "first":
            entry["status"] = "WAITING_FIRST_UPDATE"
        else:
            entry["update"] = 33001
        proof_path.write_text(json.dumps(entry))
        rec["files"]["first_update.json"] = f.identity(proof_path)
    elif defect == "wrong_observation":
        rec["observations"]["status"] = "FAILED_REQUIRES_REVIEW"
    elif defect == "file_count":
        del rec["files"]["input_check.json"]
    else:
        rec["binding"]["parent_pins"]["C0"] = f.read(tree / OLD)["parent_pins"]["CR"]
    path.write_text(json.dumps(rec))
    monkeypatch.setattr(f, "REC_PHASE", f.identity(path)["sha256"])
    with pytest.raises(ValueError, match="successful 474339"):
        f.evidence(tree)


def test_wrong_git_blob_in_historical_recovery(tree):
    path = tree / RECOVERY / "recovery_binding.json"
    record = f.read(path)
    record["proof"]["review"] += "\n"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="review text differs"):
        f.evidence(tree)


def commit(root, message):
    git(root, "add", ".")
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD").decode().strip()


def init(root):
    git(root, "init", "-q", "-b", "science")
    git(root, "config", "user.name", "Local fixture")
    git(root, "config", "user.email", "fixture@example.com")
    candidate = commit(root, "local fixture candidate")
    git(root, "checkout", "-qb", "local-review")
    (root / f.REVIEW).parent.mkdir(parents=True)
    return candidate


def recorded(root, candidate, payload, copies=1):
    path = root / f.REVIEW
    path.write_text("Test only\n" + ("```" + f.TAG + "\n" + json.dumps(payload) + "\n```\n") * copies)
    sha = commit(root, "local proof")
    return dict(reviewed_commit=candidate, review_commit=sha, proof=f.proof.review_proof(root, sha, f.REVIEW))


def test_exact_proof_rejects_duplicate_and_content_substitutions(tree):
    candidate = init(tree)
    data = f.block(tree, candidate)
    assert set(data["cells"]) == {"C0-49046", "CN-39237", "CR-39237", "CN-49046", "CR-49046"}
    assert data["operator"] == "gpt"
    assert data["c0_recovery"] == dict(deployment=f.REC_DEPLOY, job="474339", receipt=f.REC_PHASE, checkpoint=f.REC_CP)
    for count in (0, 2):
        bad = recorded(tree, candidate, data, count)
        with pytest.raises(ValueError, match="expected one favorable"):
            f.verify(tree, candidate, bad)
    for name in ("reviewed_commit", "inventory_sha256", "budget_sha256", "decision_sha256", "training_sha256",
                 "operator", "verdict", "cells", "parent_pins", "c0_recovery"):
        bad = deepcopy(data)
        if name == "parent_pins":
            bad[name]["CN"] = bad[name]["CR"]
        elif name == "c0_recovery":
            bad[name]["job"] = "110748"
        elif name == "cells":
            bad[name].append("C0-39237")
        else:
            bad[name] = OTHER_SHA if name == "reviewed_commit" else "0" * 64
        rec = recorded(tree, candidate, bad)
        with pytest.raises(ValueError, match="expected one favorable"):
            f.verify(tree, candidate, rec)
    ok = recorded(tree, candidate, data)
    assert f.verify(tree, candidate, ok) == data
    with pytest.raises(ValueError, match="wrong finish review"):
        f.verify(tree, OTHER_SHA, ok)
    with pytest.raises(ValueError, match="commit proof differs"):
        f.verify(tree, candidate, {**ok, "review_commit": OTHER_SHA})
    wrong = deepcopy(ok)
    wrong["proof"]["review"] += "change"
    with pytest.raises(ValueError, match="review text differs"):
        f.verify(tree, candidate, wrong)
    for filename in (f.AREA / "inventory.json", f.AREA / "estimate.json", Path("docs/decisioni.md")):
        path = tree / filename
        saved = path.read_bytes()
        path.write_bytes(saved + b"\n")
        with pytest.raises(ValueError, match="expected one favorable"):
            f.verify(tree, candidate, ok)
        path.write_bytes(saved)


@pytest.mark.parametrize("ref", [f.proof.REVIEW_REF, "refs/remotes/origin/claude/scaling-49046-ops-20261123"])
def test_local_git_binding_allowed_branch_and_offline_checkout(tree, ref):
    candidate = init(tree)
    verdict = f.block(tree, candidate)
    review = recorded(tree, candidate, verdict)["review_commit"]
    git(tree, "checkout", "-q", "science")
    with pytest.raises(ValueError, match="REVIEW_REQUIRED"):
        f.require_binding(tree)
    with pytest.raises(ValueError, match="not published"):
        f.bind(review, tree)
    git(tree, "update-ref", ref, review)
    with pytest.raises(ValueError, match="full SHA"):
        f.bind(review[:8], tree)
    f.bind(review, tree)
    sha = commit(tree, "fixture binding only")
    with pytest.raises(ValueError, match="unbound"):
        f.bind(review, tree)
    git(tree, "update-ref", "-d", ref)
    assert f.require_binding(tree) == dict(deployment_commit=sha, reviewed_commit=candidate,
                                           review_commit=review, parent_pins=verdict["parent_pins"])
    (tree / "extra").write_text("must not be deployed")
    with pytest.raises(ValueError, match="must be clean"):
        f.require_binding(tree)
    git(tree, "add", "extra")
    git(tree, "commit", "--amend", "-qm", "fixture binding plus unrelated change")
    with pytest.raises(ValueError, match="REVIEW_REQUIRED"):
        f.require_binding(tree)


def test_budget_remains_five_cells_with_no_recovery_allocation():
    budget = f.budget()
    assert set(budget["cells"]) == set(f.CELLS)
    assert "C0-39237" not in budget["cells"]
    assert budget["requested"] == {"gpu_h": 151, "core_h": 1208.266667}


def test_control_inventory_detects_changed_sources_recipes_and_parent_artifacts(tmp_path, monkeypatch):
    # The historical source/recipe bridge is genuine. Use tmp for this test's
    # candidate inventory, so no deployed or reviewed file is ever written.
    historical = f.recovery.AREA / "inventory.json"
    (tmp_path / historical).parent.mkdir(parents=True)
    shutil.copyfile(f.ROOT / historical, tmp_path / historical)
    for name in ("docs/decisioni.md", *f.EXTRA):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "docs/decisioni.md":
            shutil.copyfile(f.ROOT / name, path)
        else:
            path.write_text("fixture ingredient\n")
    monkeypatch.setattr(f, "ROOT", tmp_path)
    observed = f.base.inventory()
    frozen = f.inventory(observed)
    f.write(tmp_path / f.AREA / "inventory.json", frozen)
    f.check_inventory(observed)
    for group in ("current", "recipes", "controls"):
        bad = deepcopy(observed)
        bad[group]["unrelated"] = "change"
        with pytest.raises(ValueError, match="scientific sources|unrelated"):
            f.check_inventory(bad)
    changed = deepcopy(observed)
    changed["controls"]["scripts/release/contrastive_extension_jobs.py"]["bytes"] += 1
    with pytest.raises(ValueError, match="finish package changed"):
        f.check_inventory(changed)
    for member in (f.LAUNCHER, "scripts/release/finish_submit.py", str(RECOVERY / "C0-19619.json")):
        path = tmp_path / member
        saved = path.read_bytes()
        path.write_text("changed")
        with pytest.raises(ValueError, match="finish package changed"):
            f.check_inventory(observed)
        path.write_bytes(saved)
    (tmp_path / historical).write_text("{}")
    with pytest.raises(ValueError, match="modified recovery inventory"):
        f.check_inventory(observed)
