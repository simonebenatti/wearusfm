"""Local, zero-update C0/SPATIAL parity test. This script cannot submit jobs."""
import argparse
from dataclasses import replace
import hashlib
import json

import torch

from backbone_delta_check import C0_SHA, initialize, synthetic_input
from contrastive_prepare import config_from_dict
from release.contrastive_extension_recipe import recipe_bytes
from release.contrastive_long_evidence import checked_recipes
from wearusfm.training.pairing import state_sha256
from wearusfm.training.run import config_to_dict


def paired_configs():
    raw = recipe_bytes("C0", 49046)
    if hashlib.sha256(raw).hexdigest() != C0_SHA:
        raise ValueError("unexpected historical C0 recipe")
    control = config_from_dict(json.loads(raw))
    candidate = replace(control, model=replace(control.model, spatial_mixing=True))
    restored = config_to_dict(candidate)
    if (restored["model"].pop("spatial_mixing") is not True
            or restored != json.loads(raw) or restored != config_to_dict(control)):
        raise ValueError("only model.spatial_mixing may change")
    return control, candidate


@torch.no_grad()
def check():
    control, candidate = paired_configs()
    base, rng = initialize(control)
    spatial, new_rng = initialize(candidate)
    key = "tokenizer.spatial_mixer.gain"
    old, new = base.state_dict(), spatial.state_dict()
    shared = {k: v for k, v in new.items() if k != key}
    initial = state_sha256(old)
    if (new.keys() - old.keys() != {key} or new[key].shape != (2,) or new[key].count_nonzero()
            or not torch.equal(rng, new_rng) or initial != state_sha256(shared)):
        raise ValueError("unexpected initial weights or RNG")
    inp = synthetic_input()
    visible = torch.ones(sum(inp.counts), base.n_patches(inp), dtype=torch.bool)
    visible[::2, 8:16] = False
    hashes = {}
    for label, mask in (("complete", None), ("masked", visible)):
        z = base.encode(inp, mask).z
        hashes[label] = state_sha256(z)
        if not torch.isfinite(z).all() or hashes[label] != state_sha256(spatial.encode(inp, mask).z):
            raise ValueError("initial output mismatch: " + label)
    cohort = checked_recipes()[0]["initial_state_sha256"]
    config = json.dumps(config_to_dict(candidate), indent=2, allow_nan=False) + "\n"
    return {
        "scope": "CPU synthetic, update 0", "torch": torch.__version__, "seed": control.seed,
        "only_change": "model.spatial_mixing=True", "c0_recipe_sha256": C0_SHA,
        "candidate_recipe_sha256": hashlib.sha256(config.encode()).hexdigest(),
        "primary_step": candidate.max_steps, "intermediate_step": 19618,
        "decay_start": candidate.schedule.decay_start, "cpu_rng_equal": True,
        "shared_z_sha256": hashes, "shared_initial_sha256": initial, "spatial_initial_sha256": state_sha256(new),
        "cohort_initial_sha256": cohort, "matches_leonardo_initial": initial == cohort,
        "parameters_with_projector": {name: sum(p.numel() for p in model.parameters())
                                      for name, model in (("C0", base), ("SPATIAL", spatial))},
        "added_state_keys": [key],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", action="store_true")
    mode.add_argument("--require-cohort", action="store_true")
    args = parser.parse_args()
    if args.config:
        print(json.dumps(config_to_dict(paired_configs()[1]), indent=2, allow_nan=False))
    else:
        report = check()
        print(json.dumps(report, indent=2, allow_nan=False))
        if args.require_cohort and not report["matches_leonardo_initial"]:
            raise SystemExit("C0 differs from the production initialization")
