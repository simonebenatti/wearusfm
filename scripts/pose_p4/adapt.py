"""Same full encoder, exposure and physical units in both arms. No artificial mask."""
import hashlib
import math
import time

import numpy as np
import torch

from wearusfm.model.pose_head import latent_mean
from . import data


def pose_loss(output, target, valid, arm):
    """Mean over all valid joint-times of the batch in the historical crop."""
    if arm not in ("mse", "l1") or output.shape != target.shape or output.shape[1:] != (160, 20):
        raise ValueError("loss or output geometry")
    if valid.dtype != torch.bool or valid.shape != target.shape[:2]:
        raise ValueError("support")
    keep = valid[:, 6:154]
    if not keep.any(dim=1).all():
        raise ValueError("empty train crop")
    err = output[:, 6:154][keep] - target[:, 6:154][keep]
    return (err.square() if arm == "mse" else err.abs()).mean()


def order(size, recipe):
    """Cut only the very last permutation. No resampling based on model outputs."""
    rng = np.random.default_rng(recipe["seed"])
    steps, b = recipe["steps"], recipe["batch"]
    if size < b:
        raise ValueError("insufficient training support")
    return np.concatenate([rng.permutation(size) for _ in range(math.ceil(steps*b/size))])[:steps*b]


def multiplier(i, recipe):
    warm, steps = recipe["warmup"], recipe["steps"]
    if not 1 <= i <= steps or not 1 <= warm < steps:
        raise ValueError("schedule")
    if i <= warm:
        return i / warm
    return (1 + math.cos(math.pi * (i-warm)/(steps-warm))) / 2


def loader(dataset, recipe, indices=None):
    rng = torch.Generator().manual_seed(recipe["seed"])
    # Workers run only CPU preprocessing. Explicit spawn avoids inheriting CUDA.
    n = recipe["workers"]
    return torch.utils.data.DataLoader(
        dataset, batch_size=recipe["batch"], num_workers=n, collate_fn=data.collate,
        sampler=indices.tolist() if indices is not None else None, generator=rng,
        multiprocessing_context="spawn" if n else None)


def forward(model, batch, dataset, device):
    enc = model.encode(data.model_inputs(batch, device), None)
    if not enc.key_time_valid.all():
        raise ValueError("missing encoder key time")
    z = model.pose_head(latent_mean(enc.z).float())
    return z * torch.as_tensor(dataset.std, device=device) + torch.as_tensor(dataset.mean, device=device)


def digest_batch(h, batch):
    for name in ("index", "emg", "valid", "target", "qc_valid"):
        h.update(batch[name].contiguous().numpy().tobytes())
    for name in ("sets", "codes"):
        for key in sorted(batch[name]):
            h.update(batch[name][key].contiguous().numpy().tobytes())


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def train(model, dataset, recipe, arm, device, bench=False):
    # eval disables muscle dropout, not autograd. No EMA, decoder or anchor path.
    model.eval().requires_grad_(False)
    blocks = ("tokenizer", "identity", "local", "pool", "backbone", "pose_head")
    for name in blocks:
        getattr(model, name).requires_grad_(True)
    model.local.grad_checkpoint = model.backbone.grad_checkpoint = True
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=recipe["peak_lr"], weight_decay=recipe["decay"])
    count = recipe["bench_steps"] if bench else recipe["steps"]
    indices = order(len(dataset), recipe)[:count * recipe["batch"]]
    trace, seen, t0 = [], hashlib.sha256(), time.monotonic()
    start, warm = t0, recipe["bench_warmup"] if bench else 0
    batches = iter(loader(dataset, recipe, indices))
    for step in range(1, count+1):
        if step == warm+1:
            sync(device)
            start = time.monotonic()
        batch = next(batches)
        if not np.array_equal(batch["index"].numpy(), indices[(step-1)*recipe["batch"]:step*recipe["batch"]]):
            raise ValueError("stream changed")
        digest_batch(seen, batch)
        opt.param_groups[0]["lr"] = lr = recipe["peak_lr"] * multiplier(step, recipe)
        opt.zero_grad(set_to_none=True)
        loss = pose_loss(forward(model, batch, dataset, device), batch["target"].to(device).float(),
                         batch["valid"].to(device), arm)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        if step == 1:
            for name in blocks:
                if not any(p.grad is not None for p in getattr(model, name).parameters()):
                    raise ValueError("disconnected block " + name)
        norm = torch.nn.utils.clip_grad_norm_(params, recipe["clip"], error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 128 == 0 or step == count:
            trace.append(dict(step=step, loss=float(loss.detach()), lr=lr, norm=float(norm)))
            print(arm, trace[-1], flush=True)
    sync(device)
    end = time.monotonic()
    return dict(steps=count, windows=len(indices), seconds=end-t0,
                seconds_per_update=(end-start)/(count-warm),
                stream_sha256=seen.hexdigest(), order_sha256=hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
                trainable=sum(p.numel() for p in params), trace=trace)


@torch.inference_mode()
def predict(models, dataset, recipe, device, limit=None):
    for model in models.values():
        model.eval()
    outputs = {k: [] for k in models}
    stream = hashlib.sha256()
    labels, masks = [], []
    pos = 0
    total = min(limit, len(dataset)) if limit else len(dataset)
    begin = time.monotonic()
    for batch in loader(dataset, recipe, np.arange(total)):
        end = pos + len(batch["index"])
        if not np.array_equal(batch["index"].numpy(), np.arange(pos, end)):
            raise ValueError("prediction order")
        digest_batch(stream, batch)
        if dataset.split == "dev":
            labels.append(batch["target"].numpy())
            masks.append(batch["valid"].numpy())
        for k, model in models.items():
            angles = forward(model, batch, dataset, device).cpu().numpy()
            if not np.isfinite(angles).all():
                raise ValueError("nonfinite prediction")
            outputs[k].append(angles)
        pos = end
    if pos != total:
        raise ValueError("incomplete prediction")
    result = {k: np.concatenate(v) for k, v in outputs.items()}
    info = dict(seconds=time.monotonic()-begin, windows=pos, stream_sha256=stream.hexdigest())
    if dataset.split == "dev" and limit is None:
        info["per_user"] = dev_score(result["adapted"], dataset.users, np.concatenate(labels), np.concatenate(masks))
    return result, info


def dev_score(pred, users, target, valid):
    users = np.asarray(users)
    if len(pred) != len(users) or not len(users):
        raise ValueError("development coverage")
    per_user = {}
    for u in sorted(set(users)):
        take = users == u
        mask = valid[take, 6:154]
        error = pred[take, 6:154][mask].astype(float) - target[take, 6:154][mask]
        if not error.size or not np.isfinite(error).all():
            raise ValueError("invalid development score")
        per_user[str(u)] = dict(elements=error.size, mae_deg=float(np.rad2deg(np.abs(error).mean())))
    return per_user
