"""Offline 4 s readouts. No angles, identifiers or masks enter the GRU."""
import hashlib

import numpy as np
import torch
from torch import nn


SEED = 20261227
EPOCHS = 24
BATCH = 32


class LevelGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(384, 32, batch_first=True)
        self.level = nn.Linear(32, 20)
        nn.init.zeros_(self.level.weight)
        nn.init.zeros_(self.level.bias)

    def forward(self, blocks, carry):
        # [independent recordings or segments, windows, bins, features].
        # Right padding comes strictly after the last real sample of a segment.
        n, w, t, d = blocks.shape
        x = blocks.reshape(n if carry else n*w, -1, d)
        sequence, _ = self.gru(x)
        end = sequence.reshape(n, w, t, -1)[:, :, -1]
        return 10. * self.level(end)  # fixed conversion to degrees


def normalize(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite train features")
    return x.mean(axis=(0, 1), dtype=np.float64).astype('f'), x.std(
        axis=(0, 1), dtype=np.float64).clip(min=1e-5).astype('f')


def batches(segments, order):
    for start in range(0, len(order), BATCH):
        seq = [segments[i] for i in order[start:start+BATCH]]
        idx = torch.full((len(seq), max(map(len, seq))), -1, dtype=torch.long)
        for i, rows in enumerate(seq):
            idx[i, :len(rows)] = torch.as_tensor(rows)
        yield idx


def digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(train, segments, norm, carry):
    torch.manual_seed(SEED)
    net = LevelGRU()
    init = digest(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.from_numpy((train["features"] - norm[0]) / norm[1])
    mask = torch.from_numpy(train["valid"])
    residual = torch.as_tensor(train["error"], dtype=torch.float32)
    if not torch.isfinite(residual).all():
        raise ValueError("nonfinite train error")
    order_rng = np.random.default_rng(SEED)
    schedule = hashlib.sha256()
    losses, updates = [], 0
    for _ in range(EPOCHS):
        total, count = 0., 0
        for idx in batches(segments, order_rng.permutation(len(segments))):
            schedule.update(idx.numpy().astype('<i8').tobytes())
            real = idx >= 0
            row = idx[real]
            use = mask[row]
            # Label coverage changes the loss only, never the state transitions.
            if not use.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            correction = net(x[idx.clamp_min(0)], carry)[real]
            absolute = (residual[row] - correction[:, None, :]).abs().mean(-1)
            n = use.sum(1)
            values = ((absolute * use).sum(1) / n.clamp_min(1))[n > 0]
            loss = values.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += float(values.detach().sum())
            count += len(values)
        if not count or not np.isfinite(total):
            raise ValueError("invalid training epoch")
        losses.append(total / count)
    net.eval()
    return net, dict(carry=carry, init=init, final=digest(net), order=schedule.hexdigest(),
                     parameters=sum(p.numel() for p in net.parameters()), updates=updates, loss_deg=losses)


@torch.no_grad()
def predict(net, features, segments, norm, carry):
    x = torch.from_numpy((features - norm[0]) / norm[1])
    out = torch.full((len(x), 20), float("nan"))
    for idx in batches(segments, np.arange(len(segments))):
        real = idx >= 0
        out[idx[real]] = net(x[idx.clamp_min(0)], carry)[real]
    if not out.isfinite().all():
        raise ValueError("incomplete or nonfinite predictions")
    return out.double().numpy()
