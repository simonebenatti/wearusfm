"""Offline checks for the one approved C0 replacement after job 110748."""
from fractions import Fraction
from pathlib import Path
import json
import math
import runpy

import pytest


BASE = Path(__file__).resolve().parents[2] / "results/infra/contrastive_targets_20261118"
AREA = BASE / "c0_recovery_20261226"
MODULE = runpy.run_path(str(AREA / "estimate.py"))
estimate = MODULE["estimate"]


def test_published_recovery_budget_for_single_phase():
    result = estimate()
    assert (AREA / "estimate.json").read_bytes() == (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    assert result["scope"] == "contrastive-c0-recovery-20261226"
    assert result["proposal_commit"] == "c7440eace6c894e319782ae5b6287926569ab428"
    assert result["operator_record"] == "a93ae7fd6786e6c96f0623aac3e716cb8395e44d"
    assert result["checkout"] == {"wall_s": 240, "cpu": 4, "mem_gib": 2}
    assert set(result["cells"]) == {"C0-39237"}
    cell = result["cells"]["C0-39237"]
    assert (cell["start"], cell["end"], cell["updates"]) == (19618, 39237, 19619)
    assert result["observed_update_intervals"] == 33400 - 19619
    assert cell["observed_s_per_update"] == 32040 / 13781
    assert cell["benchmark_s_per_update"] == 1.3230032784243424
    projected = Fraction(32040 * 19619, 13781)
    assert cell["projection_s"] == float(round(projected, 3))
    assert cell["projection"] == result["training_projection"] == {"gpu_h": 50.681112, "core_h": 405.448893}
    assert cell["minimum_trainer_s"] == math.ceil(projected) == 45614
    assert cell["wall_s"] == 300 * (math.ceil(projected / 200) + 1) == 69000
    assert cell["trainer_limit_s"] == 68700
    assert cell["requested"] == {"gpu_h": 76.666667, "core_h": 613.333333}
    assert result["requested"] == {"gpu_h": 76.666667, "core_h": 613.6}
    assert result["accounting_margin"] == {"gpu_h": .4, "core_h": 3.6}
    assert result["envelope"] == {"gpu_h": 77.066667, "core_h": 617.2}


def test_past_consumption_distinct_from_requests_and_new_limit():
    result = estimate()
    history = result["previous_attempt_and_replacement"]
    assert (history["checkout_job"], history["checkout_elapsed_s"]) == (110551, 46)
    assert (history["failed_job"], history["failed_elapsed_s"]) == (110748, 33174)
    assert history["unused"] == {"gpu_h": 6.806667, "core_h": 54.668889}
    proposal = json.loads((BASE / "extension_recovery_20261226/estimate.json").read_bytes())
    for name in ("consumed", "original_requests_used_ids", "consumed_plus_request", "sum_of_requested"):
        item = proposal[name] if name in proposal else proposal["19618"][name]
        assert history[name] == {"gpu_h": item["gpu_h"], "core_h": item["local_h"]}
    assert history["consumed_plus_request"] == {"gpu_h": 113.526667, "core_h": 908.531111}
    assert history["sum_of_requested"] == {"gpu_h": 120.333333, "core_h": 963.2}


@pytest.mark.parametrize("name", [
    "extension_49046_20261216/estimate.json", "training_proposal_20261202/estimate.json",
    "extension_recovery_20261226/evidence.json", "extension_recovery_20261226/estimate.json",
])
def test_altered_source_bytes_refused_even_if_json_equivalent(name, monkeypatch):
    original = Path.read_bytes

    def altered(path):
        return original(path) + (b" " if path == BASE / name else b"")

    monkeypatch.setattr(Path, "read_bytes", altered)
    with pytest.raises(ValueError, match="recovery source changed: " + name):
        estimate()
