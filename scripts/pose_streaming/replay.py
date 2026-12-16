"""Batch-one replay on a held-user sample of the archived paired assessment."""
import copy
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import signal
import torch

from real_pose_paired import geometry as G
from wearusfm.data import pretraining_loader as loader
from wearusfm.harness.fm_features import load_model
from wearusfm.model import channel_codes as CC
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.fm import ModelInputs
from wearusfm.model.local_encoder import sets_to_tensors

from .report import summarize


WORK = Path("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results")
PREFLIGHT = WORK / "real_pose_paired_20261216/preflight"
MANIFEST_SHA = "ce59c9637a99b07e9e88464356bef76651e437418cbc7dec8481be157b67f204"
CHECKPOINT_SHA = "bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490"
FS = 2000
STEP = 50
HISTORY = 8000
N_TICKS = 156  # through target 153 for the 100 ms estimator


def select(manifest, support, pose_var):
    strata = {}
    for i, row in enumerate(manifest["rows"]):
        start = row["start"]
        record = manifest["records"][row["recording"]]
        G.require((row["user"], row["stem"]) == (record["user"], record["stem"]), "row/record mismatch")
        continuous = any(a <= start-HISTORY and start+HISTORY <= b for a, b in record["spans"])
        if not continuous or not np.isfinite(pose_var[i]) or support[i].mean() < .75:
            continue
        dynamic = bool(pose_var[i] >= manifest["pose_var_group_threshold"])
        key = hashlib.sha256(f"{row['user']}/{row['stem']}/{start}".encode()).digest()
        strata.setdefault((row["user"], dynamic), []).append((key, row["stem"], i))
    selected = []
    for (user, dynamic), candidates in sorted(strata.items()):
        distinct, repeats, seen = [], [], set()
        for _, stem, i in sorted(candidates):
            (repeats if stem in seen else distinct).append(i)
            seen.add(stem)
        selected.extend((i, dynamic) for i in (distinct+repeats)[:2])
    G.require(selected, "empty replay sample")
    return selected


class CausalInput:
    def __init__(self, past):
        self.sos = signal.butter(4, [20, 450], btype="bandpass", fs=FS, output="sos")
        for freq in (50., 60.):
            self.sos = np.vstack((self.sos, signal.tf2sos(*signal.iirnotch(freq, 30, fs=FS))))
        self.state = np.zeros((len(self.sos), past.shape[0], 2))
        y = self.filter(past)
        mad = np.median(np.abs(y - np.median(y, axis=1, keepdims=True)), axis=1)
        self.valid = (mad > 0) & np.isfinite(mad)
        G.require(self.valid.any(), "no active EMG channel during calibration")
        self.scale = np.float32(np.median(mad[self.valid]))
        self.history = np.ascontiguousarray(y / self.scale)

    def filter(self, x):
        y, self.state = signal.sosfilt(self.sos, x, axis=-1, zi=self.state)
        return y.astype(np.float32)

    def append(self, x):
        chunk = self.filter(x) / self.scale
        self.history = np.concatenate((self.history[:, x.shape[1]:], chunk), axis=1)
        return self.history


def encoder_inputs(montage, valid, device):
    montage = copy.deepcopy(montage)
    channels = [ch for g in montage["groups"] for ch in g["channels"]]
    G.require(len(channels) == len(valid), "calibration channel count differs")
    for ch, ok in zip(channels, valid):
        ch["qc_valid"] = bool(ok)
    code = CC.anatomy_codes(montage)
    sets = CC.attention_sets(CC.layout_from_montage(montage), 8)
    return ModelInputs([], [FS], {k:v.to(device) for k,v in codes_to_tensors(CC.pack_codes([code])).items()},
                       {k:v.to(device) for k,v in sets_to_tensors(CC.pack_attention_sets([sets])).items()},
                       [len(valid)], torch.as_tensor(valid, device=device))


def forward(model, inp, history, mu, sd):
    inp.signals = [torch.as_tensor(history, device="cuda")]
    encoded = model.encode(inp, None)
    z = encoded.z[:, [-1, -3]].mean(dim=2).float()
    angles = model.pose_head(z)[0].float().cpu().numpy()
    return np.rad2deg(angles * sd + mu)


@torch.inference_mode()
def replay_window(model, view, start, mu, sd):
    G.require(view.fs == FS, "unexpected EMG sample rate")
    # File access outside the timed interval only stages the input stream in RAM.
    # The model and calibration receive bounded slices, never the source recording.
    raw = view.read(None, start-HISTORY, start+N_TICKS*STEP)
    front = CausalInput(raw[:, :HISTORY])
    inp = encoder_inputs(view.montage, front.valid, "cuda")
    for _ in range(3):
        forward(model, inp, front.history, mu, sd)
    predictions, service = [], []
    for j in range(N_TICKS):
        a = HISTORY + j * STEP
        tic = perf_counter()
        history = front.append(raw[:, a:a+STEP])
        angles = forward(model, inp, history, mu, sd)
        elapsed = 1000 * (perf_counter()-tic)  # .cpu() above synchronizes the delivered output
        predictions.append(angles)
        service.append(elapsed)
    return np.stack(predictions), np.array(service)


def main():
    manifest_path = PREFLIGHT / "manifest.json"
    G.require(G.digest(manifest_path) == MANIFEST_SHA, "paired preflight manifest differs")
    m = json.loads(manifest_path.read_bytes())
    pin = m["inputs"]["teacher_checkpoint"]
    G.require(pin["sha256"] == CHECKPOINT_SHA, "wrong historical checkpoint")
    G.file_pin(pin["path"], pin)
    arrays = {k:np.load(G.verified_artifact(PREFLIGHT, m, k+".npy"), mmap_mode="r")
              for k in ("fm", "target", "support", "pose_var", "std", "mean")}
    selection = select(m, arrays["support"], arrays["pose_var"])
    torch.manual_seed(20261216)
    model = load_model(pin["path"], device="cuda", which="teacher")
    G.require(model.cfg.dim == 384 and model.cfg.window_ms == 100 and model.cfg.tokenizer_activation == "gelu"
              and model.cfg.k_latents == 64 and model.pose_head is not None, "wrong teacher architecture")
    mu, sd = arrays["mean"], arrays["std"]
    output = WORK / "pose_streaming_20261216" / "replay"
    output.mkdir(parents=True, exist_ok=False)
    windows, all_predictions, all_service = [], [], []
    for counter, (i, dynamic) in enumerate(selection, 1):
        row = m["rows"][i]
        record = m["records"][row["recording"]]
        for name in ("data_int16.npy", "metadata.json"):
            G.check_pin(record["files"][name], content=True)
        view = loader.SessionView.open(Path(record["emg_dir"]), True)
        p, times = replay_window(model, view, row["start"], mu, sd)
        G.require(np.isfinite(p).all(), "nonfinite teacher output")
        all_predictions.append(p)
        all_service.append(times)
        windows.append(dict(index=i, user=row["user"], stem=row["stem"], start=row["start"], dynamic=dynamic))
        print(f"{counter}/{len(selection)} {row['user']} service_p50_ms={np.median(times):.1f}", flush=True)
    seq, service = np.stack(all_predictions), np.stack(all_service)
    idx = [w["index"] for w in windows]
    y = np.rad2deg(np.asarray(arrays["target"][idx], dtype=np.float64)*sd + mu)
    offline = np.rad2deg(arrays["fm"][idx]*sd + mu)
    mask = arrays["support"][idx]
    np.savez_compressed(output/"replay.npz", row_index=idx, y_deg=y, offline_deg=offline,
                        mask=mask, predictions_deg=seq, service_ms=service)
    report = summarize(windows, y, offline, mask, seq, service)
    report.update(checkpoint_sha256=CHECKPOINT_SHA, manifest_sha256=MANIFEST_SHA, windows=windows,
                  users_expected=m["users"], device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  slurm_job=os.environ["SLURM_JOB_ID"], code_sha=os.environ["WEARUSFM_CODE_SHA"],
                  replay_sha256=G.digest(output/"replay.npz"))
    (output/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
