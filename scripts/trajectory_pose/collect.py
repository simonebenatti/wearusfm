"""One local, read-only pass over the frozen development panel; no fit or inference."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
try:
    from numba import __version__ as numba_version
except ImportError:
    numba_version = None

from . import panel, context, events, peaks


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n")


def collect(folder, stats, out, plot_input):
    out.mkdir(exist_ok=True, parents=True)
    data, audit = panel.load(folder, stats)
    keep = events.nonoverlap(data["rows"])
    valid = data["valid"][keep, 6:154]
    audit.update(nonoverlap_windows=int(len(keep)), nonoverlap_supported_crop=int(valid.any(axis=1).sum()),
                 keep_sha256=hashlib.sha256(keep.astype("<i8").tobytes()).hexdigest(),
                 protocol="e3fec1c117e0b3ec81aa9e19b28db0043b40ef41",
                 environment=dict(python=platform.python_version(), numpy=np.__version__, numba=numba_version))
    save(out / "audit.json", audit)
    print("Parità e integrità confermate.", flush=True)
    save(out / "context.json", context.analyze(data, keep))
    print("Bordi e quiete.", flush=True)
    save(out / "peaks.json", peaks.analyze(data, keep))
    print("Picchi.", flush=True)
    starts, traces = events.analyze(data, keep)
    save(out / "events.json", starts)
    save(out / "traces.json", traces)
    # Private temporary file used to render only the prespecified examples.
    block = {f"{kind}_{model}":data[model][r["row"], :, r["joint"]]
             for kind, r in traces.items() for model in ("fm", "raw", "ema", "y")}
    np.savez(plot_input, **block)
    print("Avvii e selezione delle tracce.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "stats", "out", "plot_input"):
        cli.add_argument(k, type=Path)
    collect(**vars(cli.parse_args()))
