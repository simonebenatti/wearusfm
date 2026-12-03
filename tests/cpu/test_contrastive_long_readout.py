import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import contrastive_long_readout as reader


def write(path, data):
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("arm", ["C0", "CN", "CR"])
def test_gradients_on_actual_pinned_benchmark(arm):
    ref = reader.BENCHMARK / arm / "metrics.jsonl"
    sha = reader.read(reader.PROPOSAL / "estimate.json")["arms"][arm]["metrics_sha256"]
    result = reader.prefix_gradients(ref, ref, sha)
    assert result["steps"] == [1, 576]
    assert result["values_compared"] == 2086


@pytest.mark.parametrize("change,expected", [("ulp", "grad_norm"), ("missing", "grad_norm"), ("nan", "invalid"),
                                              ("extra", "extra field"), ("dup", "expected update"), ("loss", None)])
def test_post_observer_prefix_checks(tmp_path, change, expected):
    ref = reader.BENCHMARK / "C0" / "metrics.jsonl"
    path = tmp_path / "metrics.jsonl"
    lines = ref.read_text().splitlines(keepends=True)
    row = json.loads(lines[128])
    if change == "dup":
        row["step"] = 128
    elif change == "ulp":
        row["grad_norm"] = math.nextafter(row["grad_norm"], math.inf)
    elif change == "missing":
        del row["grad_norm"]
    elif change == "nan":
        row["grad_norm"] = math.nan
    elif change == "extra":
        row["contrast_global_grad_base"] = 0.0
    else:
        row["total"] += 1
    lines[128] = json.dumps(row) + "\n"
    path.write_text("".join(lines))
    if expected:
        with pytest.raises(ValueError, match=expected):
            reader.prefix_gradients(path, ref, reader.digest(ref))
    else:
        assert reader.prefix_gradients(path, ref, reader.digest(ref))["values_compared"] == 2086


def make_phase(out, endpoint, arm="C0"):
    from contrastive_prepare import source_digest
    config = reader.read(reader.BENCHMARK / arm / "config.json")
    config["max_steps"] = endpoint
    config["schedule"]["keep_checkpoints"] = [5000, 19618]
    write(out / "config.json", config)
    raw_sha = reader.read(reader.PROPOSAL / "plan.json")["config_sha256"][f"{arm}.{endpoint}.config.json"]
    canonical = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    second = endpoint == 19618
    source = source_digest()
    summary = {"steps": endpoint, "stopped": "max_steps", "batch_per_process": 8, "workers_per_rank": 6, "world_size": 4,
               "contrastive": {"config": config["contrastive"], "optimizer_updates": endpoint, "provenance": {"source_sha256": source}},
               "contrastive_resume_warmup": {"checkpoint_step": 5000 if second else None, "policy": reader.POLICY,
                                             "applied_before_update": 5001 if second else None}}
    write(out / "summary.json", summary)
    for rank in range(4):
        profile = reader.read(reader.BENCHMARK / arm / f"numeric_profile.rank{rank}.json")
        profile.update(config_sha256=raw_sha, config_canonical_sha256=canonical, source_sha256=source,
                       phase="resume" if second else "initial")
        prefix = "numeric_profile.resume19618" if second else "numeric_profile"
        write(out / f"{prefix}.rank{rank}.json", profile)
        if second:
            h = {k: "5" * 64 for k in reader.BOUNDARY}
            h["grad_none"] = True
            write(out / f"ddp_resume_warmup.step0005001.rank{rank}.json",
                  {"schema": reader.POLICY, "rank": rank, "arm": arm, "update": 5001, "world_size": 4,
                   "failure": None, "backward_failure": None, "boundary_failure": None, "before": h, "after": h})
    if not second:
        shutil.copyfile(reader.BENCHMARK / arm / "metrics.jsonl", out / "metrics.jsonl")


@pytest.mark.parametrize("endpoint", [5000, 19618])
def test_per_phase_readout_requires_all_three_observations(tmp_path, monkeypatch, endpoint):
    from wearusfm.training import ddp_layout
    def checked_layout(path, arm, step, *, benchmark_dir):
        assert (path, arm, step, benchmark_dir) == (tmp_path, "C0", endpoint, reader.BENCHMARK / "C0")
        return "checked"
    monkeypatch.setattr(ddp_layout, "verify_layout", checked_layout)
    make_phase(tmp_path, endpoint)
    result = reader.verify_phase(tmp_path, "C0", endpoint)
    assert result["O-A"] == "checked"
    assert len(result["profiles"]) == 4
    if endpoint == 5000:
        assert result["O-B"]["values_compared"] == 2086
    else:
        assert len(result["O-C"]) == 4


@pytest.mark.parametrize("issue", ["wrong_step", "wrong_rank", "missing_rank", "changed_state", "lost_field", "failure", "other_arm"])
def test_rejects_incomplete_resumes(tmp_path, monkeypatch, issue):
    from wearusfm.training import ddp_layout
    monkeypatch.setattr(ddp_layout, "verify_layout", lambda *a, **k: {})
    make_phase(tmp_path, 19618)
    file = tmp_path / "ddp_resume_warmup.step0005001.rank3.json"
    if issue == "wrong_step":
        file = tmp_path / "summary.json"
        data = reader.read(file)
        data["contrastive_resume_warmup"]["applied_before_update"] = 5000
        write(file, data)
    elif issue == "missing_rank":
        file.unlink()
    else:
        data = reader.read(file)
        if issue == "changed_state":
            data["after"]["rng_torch_device"] = "9" * 64
        elif issue == "wrong_rank":
            data["rank"] = 1
        elif issue == "lost_field":
            del data["boundary_failure"]
        elif issue == "other_arm":
            data["arm"] = "CN"
        else:
            data["backward_failure"] = "failed"
        write(file, data)
    with pytest.raises(ValueError):
        reader.verify_phase(tmp_path, "C0", 19618)
