"""Accounting and allocation policy of the five remaining continuations."""
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import pytest

HERE = (Path(__file__).resolve().parents[2] /
        "results/infra/contrastive_targets_20261118/finish_49046_20261229")
BUDGET = runpy.run_path(str(HERE / "estimate.py"))
WALL = {"C0-49046": 19800, "CN-39237": 39000, "CR-39237": 38100,
        "CN-49046": 19800, "CR-49046": 19200}


def test_published_estimate_is_byte_reproducible_without_git_or_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    estimate = BUDGET["estimate"]()
    assert (HERE / "estimate.json").read_bytes() == (json.dumps(estimate, indent=2, allow_nan=False) + "\n").encode()
    assert estimate["scope"] == "contrastive-finish-20261229"
    for name, sha in estimate["source_sha256"].items():
        assert hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() == sha


def test_recovery_is_a_parent_and_never_part_of_the_request():
    d = BUDGET["estimate"]()
    assert d["history"]["C0"]["job"] == 474339
    assert (d["history"]["CN"]["job"], d["history"]["CR"]["job"]) == (21714, 21716)
    assert {name: cell["wall_s"] for name, cell in d["cells"].items()} == WALL
    assert d["checkout"] == {"cpu": 4, "wall_s": 240, "mem_gib": 2, "deadline": "2027-01-03T23:30:00"}
    assert d["requested"] == {"gpu_h": 151.0, "core_h": 1208.266667}
    assert d["accounting_margin"] == {"gpu_h": 2, "core_h": 16.4}
    assert d["envelope"] == {"gpu_h": 153.0, "core_h": 1224.666667}
    prior = d["prior_extension"]
    assert prior["consumed"] == {"gpu_h": 59.651111, "core_h": 477.281111}
    assert prior["consumed_plus_new_request"] == {"gpu_h": 210.651111, "core_h": 1685.547778}
    assert prior["all_requests_including_new"] == {"gpu_h": 271.333333, "core_h": 2171.466667}


@pytest.mark.parametrize("name", list(WALL))
def test_dates_and_margins_by_cell(name):
    d = BUDGET["estimate"]()
    assert d["deadline_zone"] == "Europe/Rome"
    cell = d["cells"][name]
    start, end = (19618, 39237) if name.endswith("39237") else (39237, 49046)
    n = end - start
    assert (cell["start"], cell["end"], cell["updates"]) == (start, end, n)
    final = datetime(2027, 1, 4 if end == 39237 else 5, 23, 30)
    assert cell["deadline"] == final.isoformat()
    assert final + timedelta(seconds=360) < datetime(2027, 1, 7)
    assert cell["trainer_limit_s"] == WALL[name] - 300
    upper_rate = max(cell["benchmark_s_per_update"], cell["observed_s_per_update"], 20512 / 19619)
    assert cell["minimum_trainer_s"] == math.ceil(n * upper_rate)
    assert WALL[name] - 300 < 1.5 * n * upper_rate + 300 <= WALL[name]
    assert cell["slow_exceeds_trainer_limit_before_preparation"] is True


def test_projections_use_full_allocation_elapsed_not_only_update_timers():
    d = BUDGET["estimate"]()
    assert d["updates"] == 68665
    elapsed = Fraction(20512 * 9809, 19619) + Fraction((16435 + 17118) * 29428, 14618)
    assert d["training_projection"]["gpu_h"] == float(round(elapsed / 900, 6))
    assert d["benchmark_projection"] == {"gpu_h": 99.052799, "core_h": 792.422392}
    slow = d["slow_sensitivity"]
    assert slow["reference"] == "110748" and set(slow["exceeds_limit_cells"]) == set(WALL)
    assert slow["uncapped_training"]["gpu_h"] == float(round(Fraction(32040 * 68665, 13781 * 900), 6))


@pytest.mark.parametrize("path", list(BUDGET["SOURCES"]))
def test_each_changed_file_blocks_the_estimate(tmp_path, monkeypatch, path):
    target = HERE.parent / path
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: original(p) + (b"\n" if p == target else b""))
    with pytest.raises(ValueError, match="changed cost evidence"):
        BUDGET["estimate"]()


def test_refuse_even_repinned_artificial_success_for_the_failed_attempt(monkeypatch):
    original = BUDGET["estimate"].__globals__["pinned"]
    def replace(name):
        data = original(name)
        if name.endswith("parents/C0-39237.json"):
            data["slurm_job_id"] = "110748"
        return data
    monkeypatch.setitem(BUDGET["estimate"].__globals__, "pinned", replace)
    with pytest.raises(ValueError, match="unexpected recovery parent"):
        BUDGET["estimate"]()
