"""Che cosa contiene `model_final.pt` di TEMPONet (copia sul Mac del 16/11, SHA-256 d2d4bed9...): chiavi, numero di parametri della rete, e i buffer del
denormalizzatore confrontati con `pose_stats.json` (SHA-256 757f2aee..., lo stesso file che standardizza i bersagli del FM).

Sola lettura. Uso: python controllo_checkpoint_temponet.py <cartella con model_final.pt e pose_stats.json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

d = Path(sys.argv[1])
ck, st = d / "model_final.pt", d / "pose_stats.json"
print("model_final.pt:", ck.stat().st_size, "byte, SHA-256", hashlib.sha256(ck.read_bytes()).hexdigest())
print("pose_stats.json:", st.stat().st_size, "byte, SHA-256", hashlib.sha256(st.read_bytes()).hexdigest())
sd = torch.load(str(ck), map_location="cpu", weights_only=True)
keys = list(sd)
print("chiavi dello state_dict:", len(keys), "| prefissi:", sorted({k.split(".")[0] for k in keys}))
net = {k: v for k, v in sd.items() if k.startswith("net.")}
n_float = sum(v.numel() for k, v in net.items() if v.dtype.is_floating_point and "running_" not in k)
print("valori float sotto net. esclusi running_mean/running_var:", n_float, "(run.json: parameters 71412)")
print("ultimo strato:", [(k, tuple(v.shape)) for k, v in net.items()][-2:])
stats = json.loads(st.read_text())
mu = np.asarray(stats["all"]["mean"], dtype=np.float32)
sg = np.asarray(stats["all"]["std"], dtype=np.float32)
print("buffer mu, sd:", tuple(sd["mu"].shape), tuple(sd["sd"].shape), sd["mu"].dtype)
print("mu del checkpoint == float32(pose_stats.all.mean):", bool(np.array_equal(sd["mu"].numpy(), mu)))
print("sd del checkpoint == float32(pose_stats.all.std):", bool(np.array_equal(sd["sd"].numpy(), sg)))
print("unita': media per giunto fra", float(mu.min()), "e", float(mu.max()), "| deviazione fra", float(sg.min()), "e", float(sg.max()), "(radianti)")
print("in gradi: deviazione fra", float(np.degrees(sg.min())), "e", float(np.degrees(sg.max())))
print("pose_stats: split", stats["split"], "| per_side", stats["side_criterion"]["per_side"], "| giunti", len(stats["joints"]))
