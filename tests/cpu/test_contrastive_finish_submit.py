"""Offline Mac admission tests. No shared ledger, launcher, scheduler or network."""
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import finish_submit as submit

SHA = "e" * 40
NOW = datetime.fromisoformat("2026-12-29T11:00:00+01:00").timestamp()
REC = "CONTRAST-REC-C0-39237-20261226"
CAMPAIGN = "contrastive-finish-20261229"
CHECKOUT = "CONTRAST-FIN-checkout-20261229"
LEAD = "CONTRAST-FIN-C0-49046-20261229"
# Durations and boundaries are independent of the builder. Times on the right are UTC.
JOBS = {
    "checkout": (240, "00:04:00", "2027-01-03T23:30:00", "2027-01-03T22:26:00+00:00"),
    "C0-49046": (19800, "05:30:00", "2027-01-05T23:30:00", "2027-01-05T17:00:00+00:00"),
    "CN-39237": (39000, "10:50:00", "2027-01-04T23:30:00", "2027-01-04T11:40:00+00:00"),
    "CR-39237": (38100, "10:35:00", "2027-01-04T23:30:00", "2027-01-04T11:55:00+00:00"),
    "CN-49046": (19800, "05:30:00", "2027-01-05T23:30:00", "2027-01-05T17:00:00+00:00"),
    "CR-49046": (19200, "05:20:00", "2027-01-05T23:30:00", "2027-01-05T17:10:00+00:00"),
}


@pytest.fixture(scope="module")
def signed():
    return {"deployment_commit": SHA, "reviewed_commit": "b" * 40, "review_commit": "a" * 40,
            "parent_pins": submit.review.evidence()}


@pytest.fixture(scope="module")
def configs():
    return submit.base.recipe_hashes()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def add_job(ledger, name, number, **changes):
    old = name == REC
    state = {"id": name, "job_slurm": number, "stato": "sottomesso",
             "campagna": "contrastive-c0-recovery-20261226" if old else CAMPAIGN,
             "agente": "claude" if old else "gpt",
             "codice_sha": "a18fe524e3d2d3c41497c6055db9ae61dbd884b5" if old else SHA}
    write(ledger / name / "state.json", {**state, **changes})


def proof():
    receipt = submit.read(submit.ROOT / submit.review.AREA / "parents/C0-39237.json")
    observed = receipt["observations"]["O-A"]
    return {"arm": "C0", "endpoint": 49046, "update": 39238, "cell": "C0-49046",
            "deployment_commit": SHA, "slurm_job_id": "801", "status": "FIRST_UPDATE_VERIFIED",
            "prefix_sha256": receipt["files"]["metrics.jsonl"]["sha256"],
            "O-A": {**observed, "updates": [5000, 5001, 19619, 39237, 39238]},
            "O-C": {f"ddp_resume_warmup.step0039238.rank{i}.json": str(i+1) * 64 for i in range(4)},
            "profiles": {f"numeric_profile.resume49046.rank{i}.json": str(i+5) * 64 for i in range(4)}}


def account(path, jobs, lead_state="RUNNING"):
    rows = [f"{n}|{name}|{lead_state if name == LEAD else 'COMPLETED'}|0:0" for name, n in jobs.items()]
    path.write_text("\n".join(reversed(rows)) + "\n")
    os.utime(path, (NOW, NOW))


@pytest.fixture
def offline(tmp_path, monkeypatch, signed, configs):
    ledger = tmp_path / "ledger"
    add_job(ledger, REC, 474339)
    commands = []
    inventory = []

    def capture(argv):
        assert argv[:5] == ["python3", "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py",
                            str(submit.ROOT), SHA, "--"]
        commands.append(argv[5:])
        return b'{"workdir": "fixture", "cmd": "simulation"}'

    monkeypatch.setattr(submit, "subprocess", SimpleNamespace(check_output=capture))
    monkeypatch.setattr(submit, "time", SimpleNamespace(time=lambda: NOW))
    monkeypatch.setattr(submit.review, "require_binding", lambda: signed)
    monkeypatch.setattr(submit.review, "check_inventory", lambda: inventory.append(True))

    def stage(cell):
        expected = {REC: "474339"}
        login = None
        if cell != "checkout":
            arm, step = cell.split("-")
            add_job(ledger, CHECKOUT, 800)
            expected[CHECKOUT] = "800"
            lead = None
            if step == "39237":
                number = {"CN": "21714", "CR": "21716"}[arm]
                expected[f"CONTRAST-LONG-{arm}-19618-20261203"] = number
                pins = signed["parent_pins"][arm]
                receipt, checkpoint = pins["receipt"], pins["checkpoint.pt"]
            elif cell == "C0-49046":
                number = "474339"
                receipt = "8cf9618ff3eb364c9ce070ba65eda66814d91b7adb73e29ff038888eaef56ea6"
                checkpoint = "90d1237b8ddfbfd51eece3f3f281436eaf1f3bd2d94d6a9920741b1550127805"
            else:
                number = {"CN": "802", "CR": "803"}[arm]
                parent = f"CONTRAST-FIN-{arm}-39237-20261229"
                add_job(ledger, parent, int(number))
                add_job(ledger, LEAD, 801)
                expected.update({parent: number, LEAD: "801"})
                lead = proof()
                receipt, checkpoint = "d" * 64, "f" * 64
            login = tmp_path / "login.json"
            write(login, {"cell": cell, "deployment_commit": SHA, "parent_job": number, "lead": lead,
                          "parent_receipt": receipt, "parent_checkpoint": checkpoint,
                          "recovery_receipt": submit.review.REC_PHASE,
                          "runner": {"recipe_valid": True, "release_valid": True, "execution_started": False,
                                     "source_sha256": submit.review.recovery.TRAINER,
                                     "config_sha256": configs[f"{arm}.{step}.config.json"]}})
        accounting = tmp_path / "jobs.sacct"
        account(accounting, expected)
        args = SimpleNamespace(action="command", cell=cell, sha=SHA, validation=login, accounting=accounting)
        return args, expected

    return SimpleNamespace(stage=stage, ledger=ledger, calls=commands, inventory=inventory)


def test_matrix_excludes_recovery_and_totals_only_the_remainder():
    assert set(submit.ALL) == set(JOBS) and len(submit.ALL) == 6
    assert submit.LEAD == "C0-49046"
    assert sum(submit.allocation(cell)["wall_s"] for cell in JOBS if cell != "checkout") == 135900
    assert submit.review.budget()["requested"] == {"gpu_h": 151, "core_h": 1208.266667}
    for other in ("C0-39237", "C0-19618", "CN-19618", "CR-49047", "../checkout", REC):
        with pytest.raises(ValueError, match="outside"):
            submit.submit_arguments(other, SHA)


@pytest.mark.parametrize("cell", JOBS)
def test_requires_then_offline_render_of_exact_allocation(offline, cell):
    args, expected = offline.stage(cell)
    needs = SimpleNamespace(action="requires", sha=SHA, cell=cell)
    result = submit.prepare(needs, offline.ledger)
    assert result["jobs"] == expected and result["cell"] == cell
    assert set(result["sacct_ids"].split(",")) == set(expected.values())
    assert not offline.calls
    assert submit.prepare(args, offline.ledger) == {"workdir": "fixture", "cmd": "simulation"}
    assert len(offline.inventory) == 2
    [cmd] = offline.calls
    seconds, wall, deadline, utc = JOBS[cell]
    assert cmd[:9] == ["python3", "scripts/submit_job.py", "--id", f"CONTRAST-FIN-{cell}-20261229",
                       "--agente", "gpt", "--campagna", CAMPAIGN, "--gpu-ore"]
    assert float(cmd[9]) == (0 if cell == "checkout" else seconds / 900)
    assert "--dopo" not in cmd and "--dopo-rifiuto" not in cmd
    flags = cmd[cmd.index("--") + 1:]
    assert flags[:3] == ["--no-requeue", f"--deadline={deadline}", f"--time={wall}"]
    if cell == "checkout":
        assert cmd[10:13] == ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch", "--"]
        assert flags[3:] == ["--cpus-per-task=4", "--mem=2G",
                             f"--output={submit.SCRATCH}/wearusfm_runs/%x_%j.out",
                             f"--error={submit.SCRATCH}/wearusfm_runs/%x_%j.err",
                             f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={SHA},EXPECTED_SHA={SHA}"]
    else:
        assert cmd[10] == "--"
        assert flags[3:7] == ["--signal=B:USR1@180", "--cpus-per-task=32", "--gres=gpu:4", "--mem=240G"]
        login = submit.read(args.validation)
        prefix = f"{submit.WORK}/wearusfm_campaigns/{CAMPAIGN}"
        lead = ",LEAD_JOB=801" if cell in ("CN-49046", "CR-49046") else ""
        assert flags[7:] == [f"--export=ALL,CODE_DIR={prefix},EXPECTED_SHA={SHA},TORCH_DIST_INIT_BARRIER=1,"
                             f"PARENT_JOB={login['parent_job']},PARENT_RECEIPT={login['parent_receipt']},"
                             f"PARENT_CHECKPOINT={login['parent_checkpoint']}{lead}",
                             prefix + "/scripts/slurm/finish_49046.sbatch", cell]
    boundary = datetime.fromisoformat(utc).timestamp()
    submit.check_window(cell, boundary - 1)
    with pytest.raises(ValueError, match="latest safe start"):
        submit.check_window(cell, boundary)


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("cell", JOBS)
def test_any_booking_even_a_dangling_symlink_blocks_duplicate(offline, cell, old):
    args, _ = offline.stage(cell)
    path = (submit.base.job_id("CR-49046") if old else submit.job_id(cell))
    (offline.ledger / path).symlink_to("missing")
    with pytest.raises(ValueError, match="legacy submission" if old else "ID already used"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


def test_checkout_also_rejects_stranded_campaign_directory(offline):
    args, _ = offline.stage("checkout")
    (offline.ledger / LEAD).mkdir()
    with pytest.raises(ValueError, match="campaign already used"):
        submit.prepare(args, offline.ledger)


@pytest.mark.parametrize("key,wrong", [("id", "other"), ("stato", "ambiguo"), ("codice_sha", SHA),
                                        ("job_slurm", "110748")])
def test_bad_old_recovery_denied(offline, key, wrong):
    args, _ = offline.stage("C0-49046")
    add_job(offline.ledger, REC, 474339, **{key: wrong})
    with pytest.raises(ValueError, match="wrong recovery"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


@pytest.mark.parametrize("name", [CHECKOUT, LEAD, "CONTRAST-FIN-CN-39237-20261229"])
@pytest.mark.parametrize("key,wrong", [("id", REC), ("campagna", "other"), ("agente", "claude"),
                                        ("codice_sha", "c" * 40), ("stato", "prenotato"), ("job_slurm", "12a")])
def test_wrong_campaign_ledger_identifiers(offline, name, key, wrong):
    args, _ = offline.stage("CN-49046")
    path = offline.ledger / name / "state.json"
    write(path, {**submit.read(path), key: wrong})
    with pytest.raises(ValueError, match="wrong campaign"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


def test_no_aliasing_lead_with_parent(offline):
    args, _ = offline.stage("CR-49046")
    add_job(offline.ledger, LEAD, 803)
    with pytest.raises(ValueError, match="ambiguous"):
        submit.prepare(args, offline.ledger)


@pytest.mark.parametrize("age", [-60, 301])
def test_time_window_for_accounting(offline, age):
    args, _ = offline.stage("C0-49046")
    os.utime(args.accounting, (NOW - age, NOW - age))
    with pytest.raises(ValueError, match="refresh"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "PENDING", "RUNNING", "TIMEOUT"])
def test_non_lead_parent_must_be_completed(offline, state):
    args, jobs = offline.stage("CN-49046")
    account(args.accounting, jobs, lead_state="COMPLETED")
    submit.accounting_ok(jobs, args.accounting)
    data = args.accounting.read_text().replace("802|CONTRAST-FIN-CN-39237-20261229|COMPLETED",
                                               "802|CONTRAST-FIN-CN-39237-20261229|" + state)
    args.accounting.write_text(data)
    os.utime(args.accounting, (NOW, NOW))
    with pytest.raises(ValueError, match="not admitted"):
        submit.accounting_ok(jobs, args.accounting)


@pytest.mark.parametrize("problem", ["name", "id", "signal", "lead", "missing", "extra", "duplicated"])
def test_accounting_rejects_incomplete_ambiguous_failed_rows(offline, problem):
    args, _ = offline.stage("CR-49046")
    lines = args.accounting.read_text().splitlines()
    if problem == "missing":
        lines.pop()
    elif problem == "extra":
        lines.append(lines[0])
    elif problem == "duplicated":
        lines[0] = lines[1]
    else:
        lines = [line.replace({"name": REC, "id": "474339|", "signal": "|0:0", "lead": "|RUNNING"}[problem],
                              {"name": REC+"-X", "id": "110748|", "signal": "|0:1", "lead": "|PENDING"}[problem])
                 for line in lines]
    args.accounting.write_text("\n".join(lines) + "\n")
    os.utime(args.accounting, (NOW, NOW))
    with pytest.raises(ValueError, match="accounting"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


def test_unbound_or_wrong_deployment_never_renders(offline, monkeypatch):
    args, _ = offline.stage("C0-49046")
    args.sha = "d" * 40
    with pytest.raises(ValueError, match="wrong deployment"):
        submit.prepare(args, offline.ledger)
    args.sha = SHA

    def changed():
        raise ValueError("fixture: changed package")

    monkeypatch.setattr(submit.review, "check_inventory", changed)
    with pytest.raises(ValueError, match="changed package"):
        submit.prepare(args, offline.ledger)
    monkeypatch.setattr(submit.review, "require_binding", changed)
    with pytest.raises(ValueError, match="changed package"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


@pytest.mark.parametrize("cell", JOBS)
def test_require_validation_exactly_for_gpu(offline, cell):
    args, _ = offline.stage(cell)
    args.validation = None if args.validation else args.accounting
    with pytest.raises(ValueError, match="login validation"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


@pytest.mark.parametrize("key,wrong", [("recipe_valid", False), ("release_valid", False), ("execution_started", True),
                                        ("source_sha256", "d" * 64), ("config_sha256", "e" * 64),
                                        ("recipe_valid", 1), ("release_valid", 1), ("execution_started", 0),
                                        ("unexpected", True)])
def test_bad_gpu_dry_run_never_reaches_preparer(offline, key, wrong):
    args, _ = offline.stage("CN-39237")
    record = submit.read(args.validation)
    record["runner"][key] = wrong
    write(args.validation, record)
    with pytest.raises(ValueError, match="runner"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


@pytest.mark.parametrize("cell", ["C0-49046", "CN-39237", "CR-39237"])
def test_authenticate_known_parent_tuple(offline, cell):
    args, _ = offline.stage(cell)
    data = submit.read(args.validation)
    for key in ("cell", "parent_job", "parent_receipt", "parent_checkpoint", "recovery_receipt",
                "deployment_commit", "extra", "lead"):
        write(args.validation, {**data, key: "9" * 64})
        with pytest.raises(ValueError, match="wrong login|unexpected decay proof"):
            submit.prepare(args, offline.ledger)
    assert not offline.calls


def test_deny_intermediate_with_wrong_parent_or_missing_pins(offline, signed):
    args, _ = offline.stage("CR-49046")
    data = submit.read(args.validation)
    for key, wrong in [("parent_checkpoint", submit.review.REC_CP),
                       ("parent_receipt", submit.review.REC_PHASE),
                       ("parent_checkpoint", submit.review.REC_PHASE),
                       ("parent_receipt", submit.review.REC_CP),
                       ("parent_checkpoint", signed["parent_pins"]["CR"]["checkpoint.pt"]),
                       ("parent_checkpoint", signed["parent_pins"]["C0"]["checkpoint.pt"]),
                       ("parent_receipt", signed["parent_pins"]["CN"]["receipt"]),
                       ("parent_receipt", signed["parent_pins"]["CR"]["summary.json"]),
                       ("parent_checkpoint", data["parent_receipt"]),
                       ("parent_checkpoint", "f" * 63), ("parent_receipt", "Z" * 64)]:
        write(args.validation, {**data, key: wrong})
        with pytest.raises(ValueError, match="invalid intermediate parent"):
            submit.prepare(args, offline.ledger)
    write(args.validation, {**data, "parent_job": "802"})
    with pytest.raises(ValueError, match="wrong login"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


@pytest.mark.parametrize("key", ["cell", "arm", "endpoint", "deployment_commit", "slurm_job_id", "status", "update",
                                  "prefix_sha256", "O-A", "O-C", "profiles"])
def test_first_decay_is_from_c0_and_includes_exact_layout_and_four_ranks(offline, key):
    args, _ = offline.stage("CN-49046")
    data = submit.read(args.validation)
    lead = data["lead"]
    if key == "O-A":
        lead[key]["updates"].remove(39237)
    elif key in ("O-C", "profiles"):
        lead[key].pop(next(iter(lead[key])))
    else:
        lead[key] = "wrong"
    write(args.validation, data)
    with pytest.raises(ValueError, match="wrong first decay|four phase-specific"):
        submit.prepare(args, offline.ledger)
    assert not offline.calls


def test_decay_receipts_require_matching_boundary_suffixes_and_sha():
    valid = proof()
    for key in ("O-C", "profiles"):
        for bad in ("not_sha", "wrong_boundary_or_rank"):
            mutated = deepcopy(valid)
            values = mutated[key]
            name = next(iter(values))
            if bad == "not_sha":
                values[name] = "-"
            else:
                values[name + ".bak"] = values.pop(name)
            with pytest.raises(ValueError, match="four phase-specific"):
                submit.check_lead(mutated, SHA, "801")
