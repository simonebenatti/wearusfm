"""Exercise the dry run, review proof and admission paths without submitting jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch
from frozen_campaign_support import archive

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import contrastive_extension_jobs as jobs
from release import contrastive_extension_binding as binding
from release.contrastive_long_binding import git
from test_contrastive_extension_recipe import make_parent

SHA = "a" * 40
EXTENSION_COMMIT = "d4972eebb0f58533d9be9bb494189d6d933c1bbe"


@pytest.fixture(scope="module")
def extension_tree(tmp_path_factory):
    return archive(tmp_path_factory.mktemp("extension"), EXTENSION_COMMIT,
                   "src", "scripts", binding.AREA / "inventory.json")


@pytest.fixture
def extension_sources(extension_tree, monkeypatch):
    # Replay the actual signed bytes. Leave verify_sources(), the pinned inventory,
    # the budget and all parent/recipe validation on the production code path.
    assert (extension_tree / binding.AREA / "inventory.json").read_bytes() == jobs.INVENTORY.read_bytes()
    monkeypatch.setattr(jobs, "ROOT", extension_tree)
    monkeypatch.setattr(jobs.sources, "ROOT", extension_tree)


def test_extension_rejects_live_backbone_changes():
    assert jobs.inventory()["current"]["source_sha256"] != jobs.read(jobs.INVENTORY)["current"]["source_sha256"]
    with pytest.raises(ValueError, match="inventory changed"):
        jobs.verify_sources()


def test_extension_rejects_altered_pin(extension_sources, tmp_path, monkeypatch):
    jobs.verify_sources()
    altered = jobs.read(jobs.INVENTORY)
    altered["current"]["files"]["src/wearusfm/model/backbone.py"] = "0" * 64
    copy = tmp_path / "inventory.json"
    jobs.write(copy, altered)
    monkeypatch.setattr(jobs, "INVENTORY", copy)
    with pytest.raises(ValueError, match="inventory changed"):
        jobs.verify_sources()


def test_seven_allocations_and_sources_match_frozen_estimate(extension_sources):
    observed = jobs.verify_sources()
    assert observed == jobs.read(jobs.INVENTORY)["current"]["source_sha256"]
    assert observed != jobs.sources.RELEASE_SOURCE
    data = jobs.budget()
    assert data["envelope"] == {"gpu_h": 197.066667, "core_h": 1577.2}
    assert [jobs.allocation(cell) for cell in jobs.CELLS] == [39300, 19800, 39000, 19800, 38100, 19200]
    for cell in ("checkout", *jobs.CELLS):
        args = jobs.submit_arguments(cell, SHA)
        assert args[args.index("--agente") + 1] == "claude"
        assert jobs.job_id(cell) in args and "--dopo" not in args and "--no-requeue" in args
        assert "--time=" + jobs.duration(jobs.allocation(cell)) in args
        if cell == "checkout":
            assert "--cpus-per-task=4" in args and "--mem=2G" in args and "--time=00:04:00" in args
        else:
            assert float(args[args.index("--gpu-ore") + 1]) == jobs.allocation(cell) / 900
            assert args[-1] == cell and "TORCH_DIST_INIT_BARRIER=1" in args[-3]
    subprocess.run(["bash", "-n", str(jobs.ROOT / "scripts/slurm/contrastive_extension_training.sbatch")], check=True)


def parents(tmp_path):
    """The real C0 receipt is the template for synthetic future job receipts."""
    files = tmp_path / "import"
    files.mkdir()
    raw = (jobs.AREA / "parents/C0-19618.json").read_bytes()
    accounting = []
    for arm, number in binding.PARENT_JOBS.items():
        record = json.loads(raw)
        record.update(arm=arm, cell=f"{arm}-19618", slurm_job_id=number)
        record["observations"]["arm"] = arm
        if arm != "C0":
            record["files"]["checkpoint.pt"]["sha256"] = ("b" if arm == "CN" else "c") * 64
        (files / f"{arm}-19618.json").write_bytes(raw if arm == "C0" else json.dumps(record).encode())
        accounting.append(f"{number}|CONTRAST-LONG-{arm}-19618-20261203|COMPLETED|0:0")
    (files / "parents.sacct").write_text("\n".join(accounting) + "\n")
    return files


@pytest.mark.parametrize("change", ["absent", "pending", "wrong_arm", "failed", "wrong_id", "old_review", "duplicate"])
def test_parent_collection_fails_closed(tmp_path, change):
    directory = parents(tmp_path)
    assert set(binding.collect(directory)) == set(jobs.ARMS)
    path = directory / "CN-19618.json"
    data = jobs.read(path)
    if change == "absent":
        path.rename(directory / "unavailable")
    elif change in ("pending", "duplicate"):
        evidence = directory / "parents.sacct"
        text = evidence.read_text()
        evidence.write_text(text.replace("COMPLETED", "PENDING") if change == "pending" else text * 2)
    else:
        if change == "old_review":
            data["binding"]["review_commit"] = SHA
        else:
            field = {"wrong_arm": "arm", "failed": "status", "wrong_id": "slurm_job_id"}[change]
            data[field] = "wrong"
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, FileNotFoundError)):
        binding.collect(directory)


def test_two_git_histories_require_review_of_exact_budget_and_parents(tmp_path):
    directory = parents(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "science")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    for name in ("estimate.json", "inventory.json", "parents/C0-19618.json"):
        path = root / binding.AREA / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((jobs.AREA / name).read_bytes())
    git(root, "add", ".")
    git(root, "commit", "-qm", "candidate")
    candidate = git(root, "rev-parse", "HEAD").decode().strip()
    with pytest.raises(ValueError, match="requires its own review"):
        binding.require_binding(root)
    git(root, "checkout", "-qb", "review")
    source = root / binding.REVIEW
    source.parent.mkdir(parents=True)
    decision = binding.block(root, candidate, binding.collect(directory, root))
    source.write_text("```contrastive-49046-review\n" + json.dumps(decision) + "\n```\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "review")
    reviewer = git(root, "rev-parse", "HEAD").decode().strip()
    git(root, "update-ref", binding.original.REVIEW_REF, reviewer)
    git(root, "checkout", "-q", "science")
    cr = directory / "CR-19618.json"
    saved = cr.read_bytes()
    cr.write_bytes(saved + b"\n")
    with pytest.raises(ValueError, match="matching Claude"):
        binding.bind(reviewer, directory, root)
    cr.write_bytes(saved)
    binding.bind(reviewer, directory, root)
    git(root, "add", ".")
    git(root, "commit", "-qm", "binding")
    git(root, "update-ref", "-d", binding.original.REVIEW_REF)
    signed = binding.require_binding(root)
    assert signed["parent_pins"] == decision["parent_pins"] and signed["reviewed_commit"] == candidate
    git(root, "commit", "--allow-empty", "-qm", "unreviewed")
    with pytest.raises(ValueError, match="only the extension binding"):
        binding.require_binding(root)


def ledger_entry(root, cell, number):
    name = jobs.job_id(cell)
    path = root / name
    path.mkdir()
    jobs.write(path / "state.json", {"id": name, "campagna": jobs.CAMPAIGN, "stato": "sottomesso",
                                     "codice_sha": SHA, "job_slurm": number, "creato": str(number)})
    row = root / f"{cell}.sacct"
    row.write_text(f"{number}|{name}|COMPLETED|0:0\n")
    return row


@pytest.mark.parametrize("end,lead,next_arm", [(39237, "C0", "CR"), (49046, "CN", "C0")])
def test_first_real_update_required_at_both_boundaries(tmp_path, end, lead, next_arm):
    checkout = ledger_entry(tmp_path, "checkout", 100)
    previous = {arm: ledger_entry(tmp_path, arm + "-39237", 110 + i)
                for i, arm in enumerate(jobs.ARMS)} if end == 49046 else dict.fromkeys(jobs.ARMS, checkout)
    first, second = f"{lead}-{end}", f"{next_arm}-{end}"
    if end == 39237:
        with pytest.raises(ValueError, match="C0 opens"):
            jobs.prerequisites(second, SHA, tmp_path, checkout, None)
    jobs.prerequisites(first, SHA, tmp_path, previous[lead], None)
    ledger_entry(tmp_path, first, 123)
    with pytest.raises(ValueError, match="already used"):
        jobs.prerequisites(first, SHA, tmp_path, previous[lead], None)
    with pytest.raises(ValueError, match="first verified update"):
        jobs.prerequisites(second, SHA, tmp_path, previous[next_arm], None)
    proof = tmp_path / "first.json"
    update = jobs.PARENTS[end] + 1
    data = {"cell": first, "arm": lead, "deployment_commit": SHA, "endpoint": end,
            "slurm_job_id": "123", "status": "FIRST_UPDATE_VERIFIED", "update": update,
            "O-A": {"status": "PASSED", "parameters": 270, "ranks": 4, "updates": [update]},
            "O-C": {f"ddp_resume_warmup.step{update:07d}.rank{n}.json": "a"*64 for n in range(4)},
            "profiles": {f"numeric_profile.resume{end}.rank{n}.json": "b"*64 for n in range(4)}}
    jobs.write(proof, data)
    jobs.prerequisites(second, SHA, tmp_path, previous[next_arm], proof)
    for k, bad in [("slurm_job_id", "888"), ("update", update-1), ("O-C", {}), ("profiles", dict.fromkeys("abcd")),
                   ("status", "WAITING_FIRST_UPDATE"), ("cell", second), ("deployment_commit", "c"*40)]:
        proof.write_text(json.dumps({**data, k: bad}))
        with pytest.raises(ValueError):
            jobs.prerequisites(second, SHA, tmp_path, previous[next_arm], proof)
    stamp = time.time() - 301
    os.utime(previous[next_arm], (stamp, stamp))
    with pytest.raises(ValueError, match="refresh"):
        jobs.prerequisites(second, SHA, tmp_path, previous[next_arm], proof)


@pytest.mark.parametrize("cell", list(jobs.CELLS))
def test_release_and_immutable_staging(tmp_path, monkeypatch, cell, extension_sources):
    arm, end = jobs.CELLS[cell]
    start = jobs.PARENTS[end]
    directory = parents(tmp_path)
    signed = {"deployment_commit": SHA, "review_commit": "6"*40, "reviewed_commit": "7"*40,
              "parent_pins": binding.collect(directory)}
    monkeypatch.setattr(jobs, "CHECKOUT", jobs.ROOT)
    monkeypatch.setattr(jobs.binding, "require_binding", lambda: signed)
    monkeypatch.setenv("EXPECTED_SHA", SHA)
    monkeypatch.setattr(jobs, "RUNS", tmp_path / "scratch")
    monkeypatch.setattr(jobs, "ARCHIVE", tmp_path / "work")
    monkeypatch.setattr(jobs.old, "ARCHIVE", tmp_path / "history")
    folder = jobs.archive(arm, start)
    folder.mkdir(parents=True)
    if start == 19618:
        (folder / "phase_receipt.json").write_bytes((directory / f"{arm}-19618.json").read_bytes())
    else:
        record = jobs.read(directory / f"{arm}-19618.json")
        record.update(endpoint=39237, binding=signed, cell=f"{arm}-39237", slurm_job_id="222")
        jobs.write(folder / "phase_receipt.json", record)
        control = jobs.RUNS / "control" / record["cell"]
        control.mkdir(parents=True)
        jobs.write(control / "phase_receipt.json", record)
    release = jobs.release_for(arm, end, signed)
    limit = jobs.allocation(cell) - 300
    jobs.validate_extension_release(release, jobs.BUDGET, limit)
    actual = jobs.release_for(arm, end, signed, preparation_s=327)
    jobs.validate_extension_release(actual, jobs.BUDGET, limit - 327)
    with pytest.raises(ValueError, match="allocation"):
        jobs.validate_extension_release({**actual, "preparation_s": 0}, jobs.BUDGET, limit - 327)
    for invalid in (-1, 0.1, False, limit):
        with pytest.raises(ValueError, match="time"):
            jobs.trainer_limit(cell, invalid)
    for key in ("config_sha256", "review_pin", "parent_slurm_job_id", "resume_checkpoint_sha256",
                "resume_summary_sha256", "measured_budget_sha256", "endpoint", "time_limit_s"):
        with pytest.raises((ValueError, KeyError)):
            jobs.validate_extension_release({**release, key: "changed"}, jobs.BUDGET, limit)
    for name in ("checkpoint.pt", "summary.json", "metrics.jsonl", "ddp_layout.step0005001.rank0.json"):
        (folder / name).write_bytes(b"frozen parent")
    receipt = {"files": {p.name: jobs.identity(p) for p in folder.iterdir()}}
    out = tmp_path / "out"
    jobs.stage(folder, out, receipt)
    assert not (out / "phase_receipt.json").exists()
    (out / "checkpoint.pt").write_bytes(b"new")
    assert (folder / "checkpoint.pt").read_bytes() == b"frozen parent"
    with pytest.raises(FileExistsError):
        jobs.stage(folder, out, receipt)
    with pytest.raises(ValueError, match="staged bytes"):
        jobs.stage(out, tmp_path / "other", receipt)


@pytest.mark.parametrize("endpoint", [39237, 49046])
def test_named_and_rolling_must_match_by_content(tmp_path, endpoint):
    release, cohort, state, summary = make_parent("CN", 49046)
    state["step"] = endpoint
    state["config"] = jobs.recipe("CN", endpoint)
    state["contrastive_state"]["queue"]["last_step"] = endpoint - 1
    summary["code"] = {"dir": str(jobs.CHECKOUT), "sha": SHA}
    release.update(deployment_commit=SHA, endpoint=endpoint)
    jobs.write(tmp_path / "summary.json", summary)
    torch.save(state, tmp_path / "checkpoint.pt")
    named = tmp_path / jobs.SNAPSHOT[endpoint]
    torch.save(state, named)
    jobs.check_final(tmp_path, "CN", endpoint, release)
    state["optimizer"]["state"][0]["step"] += 1
    torch.save(state, named)
    with pytest.raises(ValueError, match="inconsistent WSD"):
        jobs.check_final(tmp_path, "CN", endpoint, release)


def test_compute_node_checks_manifest_and_real_paths_in_priority_order(tmp_path, monkeypatch):
    from wearusfm.data.pose_targets import POSE_FILE, VALID_FILE
    manifest = tmp_path / "manifest.json"
    jobs.write(manifest, {"columns": ["dataset", "subject", "session", "split", "weight"],
                          "rows": [["emg2pose", "u1", "active", "pretraining", 1],
                                   ["emg2pose", "u1", "not-sampled", "pretraining", 0],
                                   ["other", "u2", "s", "pretraining", 1]]})
    roots = [tmp_path / "root1", tmp_path / "root2"]
    pose_root = tmp_path / "pose"
    targets = pose_root / "u1/active"
    targets.mkdir(parents=True)
    for name in (POSE_FILE, VALID_FILE):
        (targets / name).write_bytes(b"required")
    for path in (roots[0] / "emg2pose/u1/active", roots[1] / "emg2pose/u1/active", roots[1] / "other/u2"):
        path.mkdir(parents=True)
        jobs.write(path / "metadata.json", {})
        (path / "data_int16.npy").write_bytes(b"sample")
    jobs.write(tmp_path / "benchmark_C0.job.json", {"roots": list(map(str, roots)), "inputs": {
        "manifest": {"path": str(manifest), **jobs.identity(manifest)}}})
    monkeypatch.setattr(jobs.old, "HISTORICAL", tmp_path)
    monkeypatch.setattr(jobs, "recipe", lambda arm, end: {
        "datasets": None, "nested": None, "loader": {"pose_root": str(pose_root)}})
    assert jobs.check_inputs("C0", 39237) == {"sessions": 2, "pose_sessions": 1}
    (targets / VALID_FILE).write_bytes(b"")
    with pytest.raises(ValueError, match="missing or empty"):
        jobs.check_inputs("C0", 39237)
    (targets / VALID_FILE).write_bytes(b"required")
    (roots[0] / "emg2pose/u1/active/data_int16.npy").write_bytes(b"")
    with pytest.raises(ValueError, match="root1"):
        jobs.check_inputs("C0", 39237)
    manifest.write_bytes(b"{}")
    with pytest.raises(ValueError, match="input file differs"):
        jobs.check_inputs("C0", 39237)


@pytest.mark.parametrize("existing", ["control", "runs", "archive", None])
def test_validate_only_uses_parent_read_only_without_creating_outputs(tmp_path, monkeypatch, existing):
    monkeypatch.setattr(jobs, "RUNS", tmp_path / "scratch")
    monkeypatch.setattr(jobs, "ARCHIVE", tmp_path / "work")
    monkeypatch.setattr(jobs.old, "ARCHIVE", tmp_path / "history")
    parent = jobs.archive("C0", 19618)
    parent.mkdir(parents=True)
    calls = []
    monkeypatch.setattr(jobs, "verified_parent", lambda arm, end, signed: calls.append((arm, end)))
    monkeypatch.setattr(jobs, "check_inputs", lambda *a: pytest.fail("no corpus traversal on login"))
    def build(arm, end, signed, control, out):
        assert out == parent and control.is_dir() and control != parent
        return ["probe.py"]
    monkeypatch.setattr(jobs, "runner_args", build)
    monkeypatch.setattr(jobs.subprocess, "run", lambda args, check: calls.append((args, check)))
    if existing is not None:
        occupied = jobs.archive("C0", 39237) if existing == "archive" else jobs.RUNS / existing / "C0-39237"
        occupied.mkdir(parents=True)
        with pytest.raises(ValueError, match="no implicit retry"):
            jobs.execute("C0-39237", {}, True)
        assert not calls
    else:
        jobs.execute("C0-39237", {}, True)
        assert calls == [("C0", 39237), ([sys.executable, "probe.py", "--validate-only"], True)]
        assert not list(parent.iterdir()) and not jobs.RUNS.exists() and not jobs.ARCHIVE.exists()


@pytest.mark.parametrize("endpoint", [39237, 49046])
def test_compute_preparation_before_training_and_two_verified_archives(tmp_path, monkeypatch, endpoint):
    cell = f"CN-{endpoint}"
    parent = jobs.PARENTS[endpoint]
    number = "99911"
    monkeypatch.setenv("SLURM_JOB_ID", number)
    monkeypatch.setattr(jobs, "ARCHIVE", tmp_path / "work")
    monkeypatch.setattr(jobs.old, "ARCHIVE", tmp_path / "history")
    monkeypatch.setattr(jobs, "RUNS", tmp_path / "scratch")
    monkeypatch.setattr(jobs.subprocess, "check_output", lambda *a, **k: (
        f"JobId={number} JobName={jobs.job_id(cell)} NumNodes=1 NumCPUs=32 Partition=boost_usr_prod "
        f"QOS=normal TimeLimit={jobs.duration(jobs.allocation(cell))} AllocTRES=mem=240G,gres/gpu=4"))
    previous = jobs.archive("CN", parent)
    previous.mkdir(parents=True)
    for name in ("summary.json", "metrics.jsonl", "checkpoint.pt"):
        (previous / name).write_bytes(b"original")
    pins = {f.name: jobs.identity(f) for f in previous.iterdir()}
    monkeypatch.setattr(jobs, "verified_parent", lambda *a: {"files": pins})
    events = []
    def coverage(arm, end):
        events.append("input check")
        return {"sessions": 10, "pose_sessions": 6}
    monkeypatch.setattr(jobs, "check_inputs", coverage)
    def prepare(arm, end, signed, control, out, elapsed):
        assert elapsed >= 0 and jobs.read(control / "input_check.json")["preparation_s"] == elapsed
        assert jobs.identity(out / "checkpoint.pt") == pins["checkpoint.pt"]
        jobs.write(control / "release.json", {"time_limit_s": jobs.trainer_limit(cell, elapsed)})
        return ["probe.py"]
    monkeypatch.setattr(jobs, "runner_args", prepare)
    def fake_run(args, check):
        if "--validate-only" in args:
            events.append("validate")
            return
        assert "--nproc_per_node=4" in args
        events.append("train")
        out = jobs.RUNS / "runs" / cell
        for name in ("checkpoint.pt", jobs.SNAPSHOT[endpoint], "summary.json", "metrics.jsonl", "config.json"):
            (out / name).write_bytes(b"updated")
    monkeypatch.setattr(jobs.subprocess, "run", fake_run)
    monkeypatch.setattr("release.contrastive_extension_readout.verify_phase", lambda *a: {"status": "PASSED"})
    monkeypatch.setattr(jobs, "check_final", lambda *a: events.append("final"))
    jobs.execute(cell, {}, False)
    assert events == ["input check", "validate", "train", "final"]
    saved = jobs.archive("CN", endpoint)
    assert jobs.identity(previous / "checkpoint.pt") == pins["checkpoint.pt"]
    assert jobs.identity(saved / "phase_receipt.json") == jobs.identity(jobs.RUNS / "control" / cell / "phase_receipt.json")
    record = jobs.read(saved / "phase_receipt.json")
    assert record["status"] == "PASSED" and record["slurm_job_id"] == number
    for name in ("checkpoint.pt", jobs.SNAPSHOT[endpoint], "input_check.json", "release.json"):
        assert jobs.identity(saved / name) == record["files"][name]
