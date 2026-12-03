"""Verify the production layout comparison against the archived four-rank traces."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from wearusfm.training import ddp_layout as layout
from wearusfm.training import ddp_resume


BENCHMARK = Path(__file__).resolve().parents[2] / "results/infra/contrastive_targets_20261118/benchmark_execution_20261121"


def _production_example():
    row = json.loads((BENCHMARK / "CN/trace-0.ddp.jsonl").read_bytes().splitlines()[0])
    groups = row["rebuilt_per_bucket_param_indices"].split(",")
    sizes = [int(n) for n in row["rebuilt_bucket_sizes"].split(",")]
    entries = []
    for i, (group, size) in enumerate(zip(groups, sizes, strict=True)):
        ids = [int(pid) for pid in group.split()]
        width = 8 if i == 5 else 4
        rows = [{"id": pid, "name": f"p{pid}", "offset": j, "numel": 1} for j, pid in enumerate(ids)]
        rows[-1]["numel"] = size // width - rows[-1]["offset"]
        entries.append({"index": i, "dtype": "torch.float64" if width == 8 else "torch.float32",
                        "bytes": size, "members": rows})
    return entries


def _receipts(out, arm, transform=lambda groups, step, rank: None):
    for step in (5000, 5001):
        for rank in range(4):
            groups = _production_example()
            transform(groups, step, rank)
            row = {"schema": layout.SCHEMA, "arm": arm, "phase": "initial" if step == 5000 else "resume",
                   "rank": rank, "world_size": 4, "update": step, "host": f"node-{step}",
                   "device": f"cuda:{rank}", "layout_sha256": layout._layout_sha(groups), "layout": groups}
            (out / f"ddp_layout.step{step:07d}.rank{rank}.json").write_text(json.dumps(row))


@pytest.mark.parametrize("arm", ["C0", "CN", "CR"])
@pytest.mark.parametrize("step", [5000, 19618])
def test_layout_reconciles_every_rank_and_available_historical_reference(tmp_path, arm, step):
    _receipts(tmp_path, arm)
    result = layout.verify_layout(tmp_path, arm, step, benchmark_dir=BENCHMARK / arm)
    assert result["historical_layout"] == ("not_recorded" if arm == "C0" else "matched")
    assert (result["ranks"], result["parameters"], result["buckets"]) == (4, 270, 7)
    assert result["updates"] == ([5000] if step == 5000 else [5000, 5001])


@pytest.mark.parametrize("anomaly", ["one_resume", "all_different_from_history", "overlap", "repeated", "missing_rank", "historic_pin"])
def test_even_self_consistently_hashed_layouts_require_complete_matching_inventory(tmp_path, anomaly):
    def transform(groups, step, rank):
        first, second = groups[0]["members"][:2]
        if anomaly == "all_different_from_history" or (anomaly == "one_resume" and (step, rank) == (5001, 3)):
            first["id"], second["id"] = second["id"], first["id"]
        if anomaly == "overlap":
            second["offset"] = first["offset"]
        if anomaly == "repeated":
            second["id"] = first["id"]
    _receipts(tmp_path, "CN", transform)
    benchmark = BENCHMARK / "CN"
    if anomaly == "missing_rank":
        (tmp_path / "ddp_layout.step0005001.rank1.json").unlink()
    if anomaly == "historic_pin":
        benchmark = tmp_path
        (benchmark / "trace-0.ddp.jsonl").write_text("{}\n")
    error = {"one_resume": "Different DDP layout", "all_different_from_history": "continuous benchmark",
             "overlap": "overlapping", "repeated": "Incomplete", "missing_rank": "rank1.json",
             "historic_pin": "historical DDP reference"}[anomaly]
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        layout.verify_layout(tmp_path, "CN", 19618, benchmark_dir=benchmark)


@pytest.mark.parametrize("bad_backward,changed", [(True, False), (False, True), (True, True)])
def test_neutral_backward_reports_all_failure_reasons(tmp_path, monkeypatch, bad_backward, changed):
    class Runtime:
        cfg = SimpleNamespace(arm="CN")
        step = 5000

        def state_dict(self):
            return {}

    student, teacher = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(student.parameters())
    def backward(_):
        if changed:
            with torch.no_grad():
                student.bias.add_(1.)
        return "invalid diagnostic objective" if bad_backward else None, {}

    def gather(rows, value):
        rows[0] = value
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    ctx = SimpleNamespace(rank=0, world_size=1)
    failure = ddp_resume.prepare_reducer(backward, student, teacher, optimizer, Runtime(), [], lambda _: "digest",
                                         "cpu", ctx, tmp_path)
    receipt = json.loads((tmp_path / "ddp_resume_warmup.step0005001.rank0.json").read_bytes())
    assert receipt["backward_failure"] == ("invalid diagnostic objective" if bad_backward else None)
    assert receipt["boundary_failure"] == ("neutral DDP backward changed the scientific boundary" if changed else None)
    assert failure == "rank 0: " + receipt["failure"]
    for field in ("boundary_failure", "backward_failure"):
        if receipt[field] is not None:
            assert receipt[field] in failure


@pytest.mark.parametrize("stage,policy", [("training", None), ("training", "bad"), ("benchmark", ddp_resume.POLICY),
                                          ("calibration", ddp_resume.POLICY)])
def test_release_guard_refuses_policy_for_wrong_stage(stage, policy):
    import contrastive_run
    status = "APPROVED_FOR_TRAINING" if stage == "training" else "APPROVED_FOR_PREPARATION"
    with pytest.raises(ValueError, match="DDP resume policy differs from the stage"):
        contrastive_run.validate_release({"stage": stage, "status": status, "ddp_resume_policy": policy},
                                         stage, None, {})
