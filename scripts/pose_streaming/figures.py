"""Plot a score-independent dynamic example and the measured delivery latencies."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import CENTERS, at_deadline, delivery_ms


def window_key(window):
    identity = f"{window['user']}/{window['stem']}/{window['start']}"
    return hashlib.sha256(identity.encode()).digest()


def plot(folder, outfile):
    report = json.loads((folder / "report.json").read_text())
    bundle = folder / "replay.npz"
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != report["replay_sha256"]:
        raise ValueError("array digest differs from the completed report")
    windows = report["windows"]
    dynamic = (i for i, window in enumerate(windows) if window["dynamic"])
    i = min(dynamic, key=lambda index: window_key(windows[index]))
    index_pip = 6

    with np.load(bundle, allow_pickle=False) as data:
        predictions = data["predictions_deg"]
        done = np.array([delivery_ms(row) for row in data["service_ms"]])
        target = np.where(data["mask"][i], data["y_deg"][i, :, index_pip], np.nan)
        fig, (ax, cdf) = plt.subplots(2, 1, figsize=(8.6, 6.7), layout="constrained")
        ax.plot(CENTERS / 1000, target, color="#242e35", linewidth=1.8, label="Posa osservata")
        ax.plot(CENTERS / 1000, data["offline_deg"][i, :, index_pip], "--",
                color="#6e7381", label="Teacher offline")
        for arm, delay, color in [(0, 50, "#146788"), (1, 100, "#b84c29")]:
            offset = 2 * arm
            held, _, _ = at_deadline(predictions[i, :, arm], done[i], delay, offset)
            ax.plot(CENTERS / 1000, held[:, index_pip], color=color, label=f"Disponibile a {delay} ms")
            lags = (done[:, np.arange(6, 154) + offset] - CENTERS).ravel()
            ordered = np.sort(lags)
            percent = np.arange(1, len(ordered) + 1) / len(ordered) * 100
            cdf.plot(ordered, percent, color=color, label=f"Scadenza {delay} ms")
            cdf.axvline(delay, color=color, ls=":", lw=1)

        ax.set(title="Flessione della seconda articolazione dell’indice",
               xlabel="Tempo nella finestra (s)", ylabel="Angolo (°)")
        cdf.set(title="Tempo effettivo di consegna su tutte le finestre",
                xlabel="Latenza software (ms, scala logaritmica)",
                ylabel="Uscite consegnate (%)", xscale="log", ylim=(0, 102))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=8, frameon=False)
        cdf.legend(loc="upper left", fontsize=9, frameon=False)
        for panel in (ax, cdf):
            panel.grid(axis="y", alpha=.2)
            panel.spines[["top", "right"]].set_visible(False)
        fig.savefig(outfile, dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("outfile", type=Path)
    args = cli.parse_args()
    plot(args.folder, args.outfile)
