"""Post-readout consistency check. No targets, fitting, performance test or SLURM status change.

Usage: point PYTHONPATH to the frozen src and scripts, run with the local CN
folder. Compare the FP32 outputs stored by the extractor with those of the
authenticated pose head applied to the rounded FP16 latents.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from release import eval19618_pose as P
from wearusfm.model.pose_head import PoseHead


@torch.inference_mode()
def residual(head, path):
    with np.load(path, allow_pickle=False) as data:
        latent, prediction = data["lat"], data["pred"]
    lengths = P.Q.read_targets(path)["lengths"]
    maximum, squared, energy, n = 0., 0., 0., 0
    for start in range(0, len(lengths), 64):
        group = slice(start, start + 64)
        real = np.arange(latent.shape[1]) < lengths[group, None]
        out = head(torch.from_numpy(latent[group]).float()).numpy()[real].astype(np.float64)
        expected = prediction[group][real].astype(np.float64)
        err = out - expected
        maximum = max(maximum, float(np.max(np.abs(err))))
        squared += (err * err).sum()
        energy += (expected * expected).sum()
        n += err.size
    return {"outputs": n, "max_abs": maximum, "rms": (squared / n) ** .5,
            "rms_stored": (energy / n) ** .5, "relative_l2": (squared / energy) ** .5}


def main(directory):
    P.require(P._head() == "be9aef3169bc55926a33b9ab3bd73696f92c4ad4", "wrong deployment")
    pins = {"checkpoint.pt": "1a0223923920c49bf4f6bbd868ec432a18cb6eb73c7d35b652ff55b379ce05ba",
            "train_subset.npz": "3940a6384b59046f613c9cfec6c55f00456ccf07e2593db06f0f979e5b6d4ca1",
            "val.npz": "e71ad3e5ce4f268a6a2e7e4c2eec016bd423c28f2889b1fc716e9eb65c484e88"}
    for name, digest in pins.items():
        P.Q.verify_file(directory / name, digest)
    cp = torch.load(str(directory / "checkpoint.pt"), map_location="cpu", mmap=True, weights_only=False)
    head = PoseHead(384).eval()
    head.load_state_dict({k[len("pose_head."):]: v for k, v in cp["teacher"].items() if k.startswith("pose_head.")},
                         strict=True)
    return {"role": "post_hoc_consistency_only", "sha256": pins,
            "residuals": {name: residual(head, directory / name) for name in ("train_subset.npz", "val.npz")}}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
