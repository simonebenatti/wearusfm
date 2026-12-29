"""Fixture sintetiche comuni: albero con anello (emg2pose), DB2 (anello+sparsi), griglia (capgmyo), sparso (camargo2021)."""
import gzip, json, os
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
import wearusfm
assert wearusfm.__file__.startswith("/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt/src"), wearusfm.__file__
from test_pretraining_loader import BM, SIGMA, _write
from test_pose_targets import _pose_tree, _stats
from wearusfm.data import pretraining_loader as L
from wearusfm.ingest import capgmyo, emg2pose, ninapro_std, camargo
from wearusfm.ingest.common import montage_to_dict
from wearusfm.training import run as R
from wearusfm.training.contrastive_objectives import ContrastiveRuntime, attach_contrastive_head
from wearusfm.training.jepa import make_teacher, ema_update
from wearusfm.model.fm import WearUsFM
from spatial_mixing_check import paired_configs
KEY = "tokenizer.spatial_mixer.gain"
QUI = Path(__file__).resolve().parent

def albero(base):
    base = Path(base); root = base / "processed"; man = base / "manifest.json.gz"
    if man.exists(): return root, man, base / "pose"
    rng = np.random.default_rng(0)
    def mk(ds, sub, ses, m, n, fs, T, trials=None):
        x = rng.normal(scale=SIGMA, size=(T, n)); x += 0.7 * rng.normal(scale=SIGMA, size=(T, 1))
        meta = {"montage": montage_to_dict(m, [True] * n), "native_fs_hz": fs, "shape": [T, n], "int16_scale": 1000.0}
        if trials: meta["trials"] = trials
        _write(root / ds / sub / ses, np.round(x * 1000).astype(np.int16), meta)
    mk("emg2pose", "u1", "sessA", emg2pose.build_montage_metadata("u1", "sessA", "left"), 16, 2000., 24000)
    mk("ninapro_db2", "s01", "session1", ninapro_std.build_montage_metadata(ninapro_std.DB2, 1, "right"), 12, 2000., 18000)
    mk("camargo2021", "s01", "session1", camargo.build_montage_metadata(1, "d"), len(camargo.EMG_COLUMNS), 1000., 12000)
    m = capgmyo.build_montage_metadata(1); x = rng.normal(scale=SIGMA, size=(4, 1000, 128)) + 0.7 * rng.normal(scale=SIGMA, size=(4, 1000, 1))
    _write(root / "capgmyo" / "s01", np.round(x * 1000).astype(np.int16), {"montage": montage_to_dict(m, [True] * 128), "native_fs_hz": 1000.0, "shape": [4, 1000, 128], "int16_scale": 1000.0})
    sp = {"datasets": {d: {"pretraining": [s], "test": []} for d, s in (("emg2pose", "u1"), ("ninapro_db2", "s01"), ("capgmyo", "s01"), ("camargo2021", "s01"))}}
    rows, _ = BM.build([root], sp, {"A": .3, "B": .5, "C": .2}, .5, 1e9, 25.0)
    doc = {"params": {"quota": {"A": .3, "B": .5, "C": .2}}, "columns": list(BM.asdict(rows[0])), "rows": [list(BM.asdict(r).values()) for r in rows]}
    man.write_bytes(gzip.compress(json.dumps(doc).encode()))
    _pose_tree(base / "pose", 24000, invalid_blocks=range(50, 60)); _stats(base / "pose", mean=[.5] * 20, std=[.25] * 20)
    return root, man, base / "pose"

def configurazioni(pose_root, piccolo=False, max_s=1.0):
    """C0 e SPATIAL dalla ricetta vera a 49.046; cambiano solo percorsi, durata delle finestre, quote di copertura (e dimensioni se piccolo)."""
    out = []
    for c in paired_configs():
        loader = replace(c.loader, pose_root=str(pose_root), max_window_s=max_s, time_weighted=False)
        model = replace(c.model, dim=48, n_heads=4, k_latents=4, local_layers=1, backbone_layers=1, decoder_layers=1) if piccolo else c.model
        out.append(replace(c, loader=loader, model=model, nested=None, contrastive={**c.contrastive, "coverage_quotas": None, "coverage_exempt_datasets": ()}))
    return out

def lotto(root, man, cfg, dataset, seme=3):
    """Un batch con la sequenza di dataset richiesta, tramite il loader vero (materialize)."""
    ld = L.PretrainLoader(L.ManifestIndex.load(man, [root]), replace(cfg.loader, block_s=None), {}, None)
    rng = np.random.default_rng(seme); picked = []
    for d in dataset:
        row = next(r for r in ld.index.rows if r["dataset"] == d); v = ld.view(row)
        picked.append((row, v, L.sample_window(v, ld.cfg, rng)))
    b = ld.materialize(picked, rng)
    b.rows = [{**r, "session": f"sintetica_{i}"} for i, r in enumerate(b.rows)]
    return b

def modello(cfg, dtype=None):
    torch.manual_seed(cfg.seed)
    s = attach_contrastive_head(WearUsFM(cfg.model))
    return s if dtype is None else s.to(dtype)
