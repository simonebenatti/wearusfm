"""Exercise the gate offline with the recorded C0 stream and synthetic rank receipts."""
import json
from pathlib import Path
import shutil
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import backbone_delta_gate as gate
from release.contrastive_long_readout import BENCHMARK
from wearusfm.training import ddp_layout


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def buckets(params):
    return [{"index": pid, "dtype": str(p.dtype), "bytes": p.numel() * p.element_size(),
             "members": [{"id": pid, "name": name, "numel": p.numel(), "offset": 0}]}
            for pid, (name, p) in enumerate(params)]


def test_inventory_against_production_parameter_names_and_types():
    model, _ = gate.initialize(gate.train.phase_config("train-resume"))
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert len(params) == 272
    layout = buckets(params)
    gate._inventory(layout, params)
    with pytest.raises(ValueError, match="incomplete"):
        gate._inventory(layout[:-1], params)
    layout[-1]["members"][0]["id"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        gate._inventory(layout, params)
    layout = buckets(params)
    layout[0]["members"][0]["name"] = "different"
    with pytest.raises(ValueError, match="name"):
        gate._inventory(layout, params)


def test_two_segments_and_changed_evidence(tmp_path, monkeypatch):
    # Small tensors retain the inventory size and both exact delta names.
    model = torch.nn.Module()
    model.base = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(1)) for _ in range(270)])
    model.backbone = torch.nn.Module()
    model.backbone.temporal_delta = torch.nn.Module()
    for name in ("conv", "out"):
        setattr(model.backbone.temporal_delta, name, torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(gate, "initialize", lambda cfg: (model, None))
    monkeypatch.setenv("WEARUSFM_CODE_SHA", "a" * 40)
    layout = buckets(list(model.named_parameters()))
    initial = gate.state_sha256(model.state_dict())
    ref = BENCHMARK / "C0"
    shutil.copyfile(ref / "origin_sessions.json", tmp_path / "origin_sessions.json")
    rows = (ref / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    summary = gate._read(ref / "summary.json")
    summary.update(parameters=28657437, code={"sha": "a" * 40}, gpu_max_memory_gib=20.)
    c = summary["contrastive"]
    historical = c["initial_sha256"]
    c["initial_sha256"] = initial
    c["provenance"].update(source_sha256=gate.train.source_sha256(), deploy_sha="a" * 40)
    flags = gate._read(ref / "numeric_profile.rank0.json")["flags"]
    for phase, end, recorded in (("bench-start", 544, 544), ("bench-resume", 576, 545)):
        resumed = end == 576
        cfg = gate.train.phase_config(phase)
        raw = gate.config_to_dict(cfg)
        write(tmp_path / "config.json", raw)
        warm = {"policy": gate.POLICY, "checkpoint_step": 544 if resumed else None,
                "applied_before_update": 545 if resumed else None}
        summary.update(steps=end, contrastive_resume_warmup=warm)
        c.update(optimizer_updates=end, queue_last_step=end - 1)
        c["coverage_partial_block"].update(through_step=end - 1, updates=end - 256)
        state = dict(config=raw, step=end, world_size=4, ddp_resume_policy=gate.POLICY,
                     contrastive_initial_sha256=initial, contrastive_provenance=c["provenance"],
                     pose_stats_sha256=summary["pose_stats_sha256"], contrastive_state={"queue": {"last_step": end - 1}},
                     rank_rng=[{"torch_rng": torch.zeros(1), "cuda_rng": torch.zeros(1)} for _ in range(4)],
                     optimizer={"state": {i: {"step": torch.tensor(end), "exp_avg": torch.ones(1, 1),
                                             "exp_avg_sq": torch.ones(1, 1)} for i in (270, 271)}})
        for owner, value in (("student", 2.), ("teacher", 1.)):
            state[owner] = {key: p + value for key, p in model.state_dict().items()}
            c[f"final_{owner}_sha256"] = gate.state_sha256(state[owner])
        torch.save(state, tmp_path / "checkpoint.pt")
        pin = gate.file_sha(tmp_path / "checkpoint.pt")
        write(tmp_path / "summary.json", summary)
        (tmp_path / "metrics.jsonl").write_bytes(b"".join(rows[:end]))
        for rank in range(4):
            init = dict(trainable_tensors=[270, 272], cpu_rng_equal=True, z_bitwise_equal=True,
                        matches_leonardo_initial=True, cohort_initial_sha256=historical, delta_shared_sha256=historical,
                        c0_initial_sha256=historical, delta_initial_sha256=initial)
            profile = dict(status="PASSED", phase=phase, rank=rank, world_size=4, steps=end, initial=init,
                           flags=flags, provenance=c["provenance"], config_sha256=gate.train.config_sha256(cfg),
                           peak_memory_bytes=(20 + rank) * 2**30, channel_changes={})
            if rank == 0:
                profile["checkpoint_sha256"] = pin
            write(tmp_path / f"delta.{phase}.rank{rank}.json", profile)
            write(ddp_layout._path(tmp_path, recorded, rank), dict(schema=ddp_layout.SCHEMA, arm="C0", rank=rank,
                  world_size=4, update=recorded, phase="resume" if resumed else "initial", layout=layout,
                  layout_sha256=ddp_layout._layout_sha(layout)))
            if resumed:
                before = dict.fromkeys(gate.BOUNDARY, "b" * 64)
                before.update(grad_none=True, **report["boundary"])
                receipt = dict(schema=gate.POLICY, arm="C0", rank=rank, world_size=4, update=545,
                               failure=None, boundary_failure=None, backward_failure=None, before=before, after=before)
                write(tmp_path / f"ddp_resume_warmup.step0000545.rank{rank}.json", receipt)
        report = gate.verify_phase(tmp_path, phase)
        assert report["status"] == "PASSED" and report["steps"] == end and report["peak_memory_gib"] == 23
        assert report["seconds_per_step"] > 0 and report["origin_sha256"] == gate.ORIGINS[end]
        write(tmp_path / f"gate.{phase}.json", report)
    receipt["after"] = {**before, "grad_none": False}
    write(tmp_path / "ddp_resume_warmup.step0000545.rank3.json", receipt)
    with pytest.raises(ValueError, match="non-neutral"):
        gate.verify_phase(tmp_path, phase)
    state["optimizer"]["state"][270]["exp_avg_sq"].zero_()
    torch.save(state, tmp_path / "checkpoint.pt")
    with pytest.raises(ValueError, match="Adam/EMA"):
        gate._checkpoint(tmp_path / "checkpoint.pt", cfg, summary, list(model.named_parameters()))
    rows[0] = rows[0].replace(b'"step": 1,', b'"step": 2,')
    (tmp_path / "metrics.jsonl").write_bytes(b"".join(rows))
    with pytest.raises(ValueError, match="training record"):
        gate._metrics(tmp_path, cfg, 0, {}, 150.)
