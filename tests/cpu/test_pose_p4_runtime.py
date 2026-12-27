import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from scripts.pose_p4 import adapt, launch, run
from wearusfm.ingest import emg2pose
from wearusfm.ingest.common import montage_to_dict
from wearusfm.model.fm import WearUsFM, FMConfig

PLAN = json.loads((launch.REPO/launch.PLAN).read_bytes())
SHA = "a"*40


def released():
    return dict(PLAN, review_commit="1"*40, simone_go="synthetic", p3_status="verified", status="released")


def test_locked_release_and_commands():
    with pytest.raises(ValueError):
        launch.command(dict(PLAN, status="awaiting_claude_review"), SHA, "checkout", {})
    ids = set()
    for stage, job in PLAN["stages"].items():
        args = launch.command(released(), SHA, stage, {k: "5"*64 for k in job["parents"]})
        ids.add(args[args.index("--id")+1])
        assert ("--dopo" in args) == (stage == "index")
        assert ("--gres=gpu:1" in args) == bool(job["gpus"])
    assert len(ids) == 7
    with pytest.raises(ValueError):
        launch.command(released(), SHA, "select", {"l1":"e"*64})
    changed = copy.deepcopy(released())
    changed["recipe"]["steps"] *= 2
    with pytest.raises(ValueError):
        launch.command(changed, SHA, "checkout", {})


def test_weighting_masks_and_units():
    pred = torch.zeros(2, 160, 20, requires_grad=True)
    truth = torch.full_like(pred, float("nan"))
    truth[0, 6] = 2.
    truth[1, 150:153] = -1.
    truth[:, 154:] = 100.
    mask = torch.isfinite(truth[:, :, 0])
    mse = adapt.pose_loss(pred, truth, mask, "mse")
    l1 = adapt.pose_loss(pred, truth, mask, "l1")
    assert mse.item() == 1.75 and l1.item() == 1.25
    l1.backward()
    assert pred.grad.isfinite().all() and (pred.grad[0, 6] < 0).all()
    assert pred.grad[:, 154:].count_nonzero() == 0
    with pytest.raises(ValueError):
        adapt.pose_loss(pred, truth, ~torch.ones_like(mask), "mse")


def test_budget_global_and_eval_limits():
    def gate(x=.5, y=.05, f=.6):
        return run.resource_gate(dict(mse=.3, l1=x), y, f, PLAN["recipe"], 1800)["passed"]
    assert gate() and not gate(x=4) and not gate(y=.16) and not gate(f=.86)


def test_parent_integrity(tmp_path):
    p = tmp_path/"index"
    p.mkdir()
    content = p/"index.json"
    content.write_bytes(b"{}")
    row = dict(stage="index", code_sha=SHA, plan_sha256="b"*64, complete=True, job_id="10",
               artifacts={"index.json":hashlib.sha256(b"{}").hexdigest()})
    file = p/"receipt.json"
    run.write_json(file, row)
    args = (tmp_path, "index", run.digest(file), SHA, "b"*64)
    assert run.read_parent(*args) == row
    with pytest.raises(ValueError):
        run.read_parent(*args[:-1], "x"*64)
    content.write_bytes(b"[]")
    with pytest.raises(ValueError):
        run.read_parent(*args)


class Tiny:
    std = np.linspace(.08, .5, 20).astype(np.float32)
    mean = np.linspace(-.3, .7, 20).astype(np.float32)

    def __init__(self, split):
        self.split = split
        self.users = [split+str(i) for i in range(12)]
        self.montage = montage_to_dict(emg2pose.build_montage_metadata("abc", "rec", "left"), [True]*16)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, i):
        rng = np.random.default_rng(i)
        return dict(emg=rng.standard_normal((16,8000)).astype(np.float32), valid=np.ones(160, bool),
                    target=rng.standard_normal((160,20))*.1, montage=self.montage, index=i, user=self.users[i])


def test_real_forward_update_dev_and_lock():
    cfg = FMConfig(dim=16, n_heads=4, k_latents=4, local_layers=1, backbone_layers=1,
                   decoder_layers=1, muscle_dropout=.4, window_ms=100, tokenizer_activation="gelu", pose_head=True)
    torch.manual_seed(0)
    initial = WearUsFM(cfg)
    torch.nn.init.normal_(initial.pose_head.out.weight, std=.1)
    fit, dev = Tiny("fit"), Tiny("dev")
    recipe = dict(PLAN["recipe"], steps=3, batch=2, workers=0, warmup=1)
    arms = {}
    for arm in ("mse", "l1"):
        model = copy.deepcopy(initial)
        stats = adapt.train(model, fit, recipe, arm, "cpu")
        assert not torch.equal(model.pose_head.out.weight, initial.pose_head.out.weight)
        assert not torch.equal(model.tokenizer.proj.weight, initial.tokenizer.proj.weight)
        assert all(torch.equal(p, q) for p,q in zip(model.decoder.parameters(), initial.decoder.parameters()))
        _, internal = adapt.predict({"adapted":model}, dev, recipe, "cpu")
        arms[arm] = dict(stage=arm, fit=dict(users=fit.users), dev=dict(users=dev.users),
                         initial_sha256="test", context={}, parents={}, training=stats,
                         internal=internal, artifacts={"model.pt":arm})
    lock = run.select(arms, recipe)
    assert lock["selected"] == min(lock["dev_mae_deg"], key=lock["dev_mae_deg"].get)
    arms["l1"]["internal"] = copy.deepcopy(arms["mse"]["internal"])
    assert run.select(arms, recipe)["selected"] == "mse"
    arms["l1"]["training"]["stream_sha256"] = "unpaired"
    with pytest.raises(ValueError, match="training mismatch"):
        run.select(arms, recipe)
