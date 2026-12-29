"""Integrity and progress checks for the five remaining cells. CPU fixtures only."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import contrastive_c0_inputs as inputs
from release import contrastive_c0_monitor as monitor
from test_contrastive_c0_inputs import corpus


CELLS = [("CN", 19618, 39237), ("CR", 19618, 39237),
         ("C0", 39237, 49046), ("CN", 39237, 49046), ("CR", 39237, 49046)]


@pytest.mark.parametrize("arm,start,end", CELLS)
def test_scan_uses_exact_arm_with_unchanged_sampling(corpus, monkeypatch, arm, start, end):
    original = inputs.check_inputs("C0", 39237)
    root = inputs.jobs.old.HISTORICAL
    history = root / "benchmark_C0.job.json"
    if arm != "C0":
        history.rename(root / f"benchmark_{arm}.job.json")
    recipe = inputs.jobs.recipe

    def specific(a, e):
        assert (a, e) == (arm, end)
        return recipe(a, e)

    monkeypatch.setattr(inputs.jobs, "recipe", specific)
    report = inputs.check_inputs(arm, end, finish=True)
    for k in ("sessions", "pose_sessions", "arrays", "sessions_by_dataset", "inputs_sha256",
              "metadata_and_header_inventory_sha256"):
        assert report[k] == original[k]

    def snapshot(data):
        return [(s["session_sha256"], [p["payload_sample_sha256"] for p in s["arrays"]])
                for s in data["sampling"]["sessions"]]

    assert snapshot(report) == snapshot(original)
    corpus.inputs["manifest"].write_bytes(b"wrong")
    with pytest.raises(ValueError, match="input file differs"):
        inputs.check_inputs(arm, end, finish=True)


@pytest.mark.parametrize("arm,end", [("C0", 39237), ("CN", 49046.), ("CR", 39238), ("C0", True),
                                    ("C0", 33000), ("XX", 39237), ("CN", 19618)])
def test_wrong_or_completed_cell_never_reaches_inputs_or_child(tmp_path, monkeypatch, arm, end):
    def forbidden(*args, **kwargs):
        pytest.fail("unavailable cell reached an operational path")

    monkeypatch.setattr(inputs.jobs, "recipe", forbidden)
    monkeypatch.setattr(monitor.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="remaining"):
        inputs.check_inputs(arm, end, finish=True)
    with pytest.raises(ValueError, match="remaining"):
        monitor.run_monitored(["forbidden"], tmp_path, tmp_path, 200, cell=f"{arm}-{end}")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("arm,start,end", CELLS)
def test_progress_dose_tail_and_projection(tmp_path, arm, start, end):
    cell = f"{arm}-{end}"
    path = tmp_path / "metrics.jsonl"
    for step in (start, end):
        path.write_text(json.dumps({"step": step}) + "\n")
        assert monitor._tail(path, 0, cell=cell)[1] == step
    for step in (start-1, end+1):
        path.write_text(json.dumps({"step": step}) + "\n")
        with pytest.raises(ValueError, match=cell):
            monitor._tail(path, 0, cell=cell)
    state = monitor._Progress(1000, cell=cell)
    assert state.step == start
    events = {r["event"]: r for r in state.observe(600, "sample", start + 500)}
    assert events["eta_over_budget"]["eta_s"] == 1.2 * (end - start - 500)
    assert events["heartbeat"]["updates"] == 500
    assert all(r["cell"] == cell for r in events.values())
    list(state.observe(900, "sample", end))
    alarm = {r["event"] for r in state.observe(1081, "tick", None)}
    assert "save_pending_180s" in alarm and "no_progress_180s" not in alarm


@pytest.mark.parametrize("arm,start,end", CELLS)
def test_monitor_propagates_child_metrics_and_labels(tmp_path, monkeypatch, capfd, arm, start, end):
    cell = f"{arm}-{end}"
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps({"step": start}) + "\n")

    def child(cmd, check):
        assert check is True
        with path.open("a") as out:
            print(json.dumps({"step": end}), file=out)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(monitor.subprocess, "run", child)
    assert monitor.run_monitored(["synthetic"], tmp_path, tmp_path, 200, cell=cell).returncode == 0
    rows = [json.loads(v) for v in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert rows[-1] == json.loads((tmp_path / "progress.json").read_text())
    assert rows[-1]["last_observed_step"] == end and rows[-1]["updates"] == end - start
    assert rows[-1]["previous_phase"] == "validation_save"
    assert all(r["cell"] == cell and r["read_error"] is None for r in rows)
    logs = capfd.readouterr().err.splitlines()
    assert len(logs) == len(rows) and all(v.startswith(f"[{cell} progress] ") for v in logs)


def test_progress_owners_never_share_bounds():
    first = monitor._Progress(100, cell="CR-39237")
    second = monitor._Progress(100, cell="C0-49046")
    legacy = monitor._Progress(100)
    for instance, expected in ((first, 19618), (second, 39237), (legacy, 19618)):
        assert instance.step == expected
        events = list(instance.observe(3, "sample", expected + 1))
        assert events[0]["updates"] == 1
        assert events[0].get("cell") == instance.cell
