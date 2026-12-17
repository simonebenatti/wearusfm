"""Offline CPU check at update zero. A local match does not release a training job.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -B scripts/backbone_delta_check.py
"""
import argparse
from dataclasses import replace
import hashlib
import json

import torch

from contrastive_prepare import config_from_dict
from release.contrastive_extension_recipe import recipe, recipe_bytes
from release.contrastive_long_evidence import checked_recipes
from wearusfm.ingest import emg2pose
from wearusfm.ingest.common import montage_to_dict
from wearusfm.model import channel_codes as cc
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.fm import ModelInputs, WearUsFM
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.training.contrastive_objectives import attach_contrastive_head
from wearusfm.training.pairing import state_sha256
from wearusfm.training.run import config_to_dict


# C0.49046.config.json in extension_49046_20261216/inventory.json at d4972eeb.
C0_SHA = "82a050400f690565738b9e6a9391a6e17f3858ca30e94e7af2e548b5f164de17"
PREFIX = "backbone.temporal_delta."


def synthetic_input():
    montage = emg2pose.build_montage_metadata("synthetic", "synthetic", "left")
    meta = montage_to_dict(montage, [True] * montage.n_channels)
    layout = cc.layout_from_montage(meta)
    signal = torch.randn(16, 2000, generator=torch.Generator().manual_seed(42))
    return ModelInputs([signal], [2000.], codes_to_tensors(cc.pack_codes([cc.anatomy_codes(meta)])),
                       sets_to_tensors(cc.pack_attention_sets([cc.attention_sets(layout, 8)])),
                       [16], torch.as_tensor(layout.qc_valid))


def initialize(cfg):
    torch.manual_seed(cfg.seed)
    model = attach_contrastive_head(WearUsFM(cfg.model)).eval()
    return model, torch.get_rng_state()


def paired_configs():
    raw = recipe("C0", 49046)
    if hashlib.sha256(recipe_bytes("C0", 49046)).hexdigest() != C0_SHA:
        raise ValueError("Unexpected C0 recipe")
    cfg = config_from_dict(raw)
    delta = replace(cfg, model=replace(cfg.model, temporal_delta=True))
    for run, enabled in ((cfg, False), (delta, True)):
        restored = config_to_dict(run)
        if restored["model"].pop("temporal_delta", False) is not enabled or restored != raw:
            raise ValueError("Expected the C0 recipe with only temporal_delta changed")
    return cfg, delta


@torch.no_grad()
def check():
    cfg, delta = paired_configs()
    base, rng = initialize(cfg)
    candidate, new_rng = initialize(delta)
    if not torch.equal(rng, new_rng):
        raise ValueError("CPU RNG diverged during initialization")
    old, new = base.state_dict(), candidate.state_dict()
    initial = state_sha256(old)
    shared = state_sha256({k: v for k, v in new.items() if not k.startswith(PREFIX)})
    full = state_sha256(new)
    if (shared != initial or full == initial or any(k.startswith(PREFIX) for k in old)
            or new.keys() - old.keys() != {PREFIX + "conv.weight", PREFIX + "out.weight"}):
        raise ValueError("Unexpected shared state or missing delta tensors")
    inp = synthetic_input()
    z = base.encode(inp).z
    if not torch.isfinite(z).all() or state_sha256(z) != state_sha256(candidate.encode(inp).z):
        raise ValueError("Nonfinite or unequal initial backbone outputs")

    cohort_sha = checked_recipes()[0]["initial_state_sha256"]
    counts = [sum(p.numel() for p in m.parameters()) for m in (base, candidate)]
    delta_recipe = (json.dumps(config_to_dict(delta), indent=2, allow_nan=False) + "\n").encode()
    return {"scope": "CPU synthetic, update 0", "torch": torch.__version__, "seed": cfg.seed,
            "c0_recipe_sha256": C0_SHA, "only_change": "model.temporal_delta=True",
            "candidate_recipe_sha256": hashlib.sha256(delta_recipe).hexdigest(),
            "primary_step": delta.max_steps, "intermediate_step": 19618, "decay_start": delta.schedule.decay_start,
            "trainable_tensors": [sum(p.requires_grad for p in m.parameters()) for m in (base, candidate)],
            "cpu_rng_equal": True, "z_bitwise_equal": True, "z_shape": list(z.shape),
            "c0_initial_sha256": initial, "delta_shared_sha256": shared, "delta_initial_sha256": full,
            "cohort_initial_sha256": cohort_sha, "matches_leonardo_initial": initial == cohort_sha,
            "parameters_with_projector": {"C0": counts[0], "candidate": counts[1], "added": counts[1] - counts[0]},
            "added_state_keys": sorted(new.keys() - old.keys())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", action="store_true", help="Print the candidate recipe without running a job")
    mode.add_argument("--require-cohort", action="store_true", help="Fail if C0 differs from the production initialization")
    args = parser.parse_args()
    if args.config:
        print(json.dumps(config_to_dict(paired_configs()[1]), indent=2, allow_nan=False))
    else:
        report = check()
        print(json.dumps(report, indent=2, allow_nan=False))
        if args.require_cohort and not report["matches_leonardo_initial"]:
            raise SystemExit("C0 initialization differs from the historical production cohort")
