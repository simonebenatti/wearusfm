"""zero_hidden_samples: hash dei byte su ingressi casuali con negativi, -0.0, NaN, inf. Base e candidato in processi separati."""
import hashlib, json, sys, math
import torch, wearusfm
print("import", wearusfm.__file__, file=sys.stderr)
from wearusfm.model.fm import zero_hidden_samples
out = {}
for fs in (200., 1000., 2000., 2048., 1111., 5120.):
    for dtype in (torch.float32, torch.float64):
        for case in range(6):
            g = torch.Generator().manual_seed(int(fs) * 10 + case)
            counts = [8, 3]; sig = []
            for c in counts:
                n = int(fs * (1 + case * .137)) + case
                x = torch.randn(c, n, generator=g, dtype=dtype)
                u = torch.rand(c, n, generator=g)
                x[u < .02] = float("nan"); x[(u > .02) & (u < .03)] = float("inf"); x[(u > .03) & (u < .04)] = -float("inf"); x[(u > .04) & (u < .06)] = -0.
                sig.append(x)
            p = max(int(math.floor(x.shape[-1] / fs / .025 + 1e-9)) for x in sig) + (case % 3) - 1
            vis = torch.rand(11, p, generator=g) > .5
            y = zero_hidden_samples(sig, [fs, fs], vis, counts, .025)
            out[f"{int(fs)}_{str(dtype)[6:]}_{case}"] = hashlib.sha256(b"".join(t.numpy().tobytes() for t in y)).hexdigest()
            assert all(a.dtype == b.dtype for a, b in zip(sig, y))
print(json.dumps(out, indent=0))
