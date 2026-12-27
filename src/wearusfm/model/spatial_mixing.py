"""Local signed spatial contrast before the continuous temporal filters."""

import torch
from torch import nn

from wearusfm.model.channel_codes import PAIR_GRID, PAIR_RING


class SpatialMixer(nn.Module):
    """Mix a single montage at its native sampling rate using packed geometry.

    The caller has already zeroed hidden samples. A zero amplitude does not tell
    us whether a channel is visible. The same availability mask must be applied
    to both ends of each edge, including the denominator of the local mean.
    """

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(2))  # ring, grid. No RNG draw.

    def forward(self, x, available, sets, offset):
        n = len(x)
        # attention_sets: self, then neighbors ordered by distance. At most
        # four cardinal neighbors on a grid, two neighbors on a ring.
        rows = (slice(offset, offset + n), slice(1, 5))
        idx = sets["index"][rows] - offset
        kind = sets["pair_type"][rows]
        dist = sets["dist"][rows]
        metric = (kind == PAIR_RING) | (kind == PAIR_GRID)
        valid = metric & ((dist - 1).abs() <= 1e-5) & (idx >= 0) & (idx < n)
        valid = valid & (idx != torch.arange(n, device=x.device)[:, None])
        neighbors = idx.masked_fill(~valid, 0)
        use = valid[..., None] & available[neighbors] & available[:, None, :]
        # Mean of differences gives exactly zero for common-mode signals.
        diff = torch.where(use, x[:, None, :] - x[neighbors], 0.)
        contrast = diff.sum(dim=1) / use.sum(dim=1).clamp_min(1).to(x.dtype)
        # Keep a connected zero gradient for DDP batches with only sparse sets.
        grid = (kind == PAIR_GRID).any(dim=1)
        scale = torch.tanh(self.gain).to(x.dtype)
        return x + torch.where(grid, scale[1], scale[0])[:, None] * contrast
