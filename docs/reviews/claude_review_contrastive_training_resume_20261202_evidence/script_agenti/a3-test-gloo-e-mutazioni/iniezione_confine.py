"""Single-process Gloo check that prepare_reducer's boundary comparison catches injected perturbations.
Run with PYTHONPATH=<tree>/src. Prints one line per injection."""
import os
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from wearusfm.training.ddp_resume import prepare_reducer


class Runtime:
    def __init__(self):
        self.cfg = SimpleNamespace(arm="CN")
        self.step = 4
        self.queue = {"x": torch.zeros(3)}
        self.scratch = torch.zeros(2)

    def state_dict(self):
        return {"queue": self.queue, "step": self.step}


def make():
    torch.manual_seed(0)
    s = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3))
    t = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3))
    opt = torch.optim.Adam(s.parameters())
    s(torch.randn(4, 3)).sum().backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return s, t, opt


def main():
    tmp = Path(tempfile.mkdtemp(dir=sys.argv[1]))
    dist.init_process_group("gloo", init_method=(tmp / "store").as_uri(), rank=0, world_size=1)
    ctx = SimpleNamespace(rank=0, world_size=1)
    micros = [SimpleNamespace(anchor_targets={"a": torch.ones(2)}, x=torch.randn(4, 3))]
    digest = lambda ms: str([m.x.sum().item() for m in ms])  # noqa: E731

    def inj(name, fn):
        s, t, opt = make()
        rt = Runtime()
        out = tmp / name; out.mkdir()

        def backward(iso):
            s.train(); s(micros[0].x).sum().backward()  # BN running stats change in train mode
            fn(s, t, opt, iso, rt)
            return None, {}
        f = prepare_reducer(backward, s, t, opt, rt, micros, digest, "cpu", ctx, out)
        print(f"{name:32s} -> {f}")

    inj("none (BN stats restored)", lambda *a: None)
    inj("python RNG drawn", lambda *a: random.random())
    inj("numpy RNG drawn", lambda *a: np.random.rand())
    inj("torch RNG drawn", lambda *a: torch.rand(1))
    inj("param changed in place", lambda s, *a: s[0].weight.data.add_(1e-6))
    inj("optimizer state changed", lambda s, t, opt, *a: opt.state[s[0].weight]["exp_avg"].add_(1e-6))
    inj("live runtime queue mutated", lambda s, t, opt, iso, rt: rt.queue["x"].add_(1))
    inj("live runtime scratch mutated", lambda s, t, opt, iso, rt: setattr(rt, "scratch", torch.ones(2)))
    inj("isolated copy mutated", lambda s, t, opt, iso, rt: iso.queue["x"].add_(1))
    inj("input micro mutated", lambda *a: micros[0].x.mul_(2))
    inj("anchor target mutated", lambda *a: micros[0].anchor_targets["a"].mul_(2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
