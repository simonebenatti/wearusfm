"""Verify the flags at the entry point used by torchrun and at the trainer boundary."""
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import contrastive_run as entry
import contrastive_numeric_profile as profile
from test_contrastive_runtime import _config


@pytest.mark.parametrize("stage", ["training", "calibration", "benchmark"])
def test_actual_command_passes_neutral_policy_only_to_training(tmp_path, monkeypatch, stage):
    cfg = _config(tmp_path, "CN", calibration=(stage == "calibration"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(entry.R.config_to_dict(cfg)))
    release = tmp_path / "release.json"
    source = entry.source_digest()
    release.write_text(json.dumps({"stage": stage, "phase": "initial" if stage == "training" else "full",
                                   "source_sha256": source, "inputs": {"manifest": "m"}}))
    inp = tmp_path / "input.json"
    inp.write_text('{"scales": {}, "window_s": {}}')
    argv = ["contrastive_run", "--stage", stage, "--config", str(config), "--release", str(release),
            "--manifest", str(inp), "--scales", str(inp), "--window-seconds", str(inp),
            "--out-dir", str(tmp_path / "run"), "--time-limit-s", "100", "--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(entry, "validate_recipe", lambda *a: cfg)
    monkeypatch.setattr(entry, "validate_release", lambda *a, **k: None)
    monkeypatch.setattr(entry.R, "check_input_files", lambda *a: None)
    monkeypatch.setattr(entry.R, "dist_from_env", lambda: entry.R.DistContext(0, 4, 0))
    monkeypatch.setattr(entry.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(entry.torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(entry.torch.distributed, "init_process_group", lambda _: None)
    monkeypatch.setattr(entry.torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(profile, "numeric_profile", lambda **k: nullcontext({}))
    import contrastive_target_resume
    monkeypatch.setattr(contrastive_target_resume, "trace_resume_updates", lambda *a: nullcontext())
    calls = []
    def train(actual, *args, **kwargs):
        calls.append(kwargs["contrastive_resume_warmup"])
        return {"stopped": "max_steps", "steps": actual.max_steps}
    monkeypatch.setattr(entry.R, "train", train)
    entry.main()
    assert calls == [stage == "training"]


@pytest.mark.parametrize("mode", ["no_distributed", "no_contrastive", "calibration", "old_checkpoint"])
def test_trainer_enforces_policy_before_any_update(tmp_path, monkeypatch, mode):
    cfg = _config(tmp_path, "CN", calibration=(mode == "calibration"))
    ctx = entry.R.DistContext() if mode == "no_distributed" else entry.R.DistContext(0, 4, 0)
    if mode == "no_contrastive":
        cfg = replace(cfg, contrastive=None)
    if ctx.active:
        monkeypatch.setattr(entry.torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(entry.torch.distributed, "get_rank", lambda: 0)
        monkeypatch.setattr(entry.torch.distributed, "get_world_size", lambda: 4)
    if mode == "old_checkpoint":
        entry.torch.save({"step": 5000}, tmp_path / "checkpoint.pt")
    expected = "differs from the original" if mode == "old_checkpoint" else "requires distributed contrastive training"
    with pytest.raises(ValueError, match=expected):
        entry.R.train(cfg, tmp_path / "unused", [tmp_path], tmp_path, device="cpu", dist=ctx,
                      contrastive_resume_warmup=True)
