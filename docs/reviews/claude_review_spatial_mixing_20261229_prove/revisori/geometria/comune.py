"""Montaggi veri (solo metadati) e regola dei vicini del mixer, letta anche dal mixer stesso con impulsi."""
import json, sys
from pathlib import Path
import numpy as np, torch
import wearusfm
WT = "/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt"
assert wearusfm.__file__.startswith(WT + "/src"), wearusfm.__file__
from wearusfm.ingest import (camargo, capgmyo, csl_hdemg, emg2pose, emg2qwerty, grabmyo, hyser, ninapro_db10, ninapro_db5,
                             ninapro_db6, ninapro_db8, ninapro_std, putemg, zhang2026)
from wearusfm.ingest.common import montage_to_dict
from wearusfm.metadata.schema import Chirality
from wearusfm.model import channel_codes as cc
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.spatial_mixing import SpatialMixer
torch.set_num_threads(1)
CFG = json.loads(Path(WT, "results/infra/spatial_mixing_20261227/config_49046.json").read_text())
QUOTE = CFG["contrastive"]["coverage_quotas"]
K = CFG["loader"]["k_neighbors"]

def d(m, qc=None):
    return montage_to_dict(m, [True] * m.n_channels if qc is None else qc)

HY = [(a, i, j) for a in hyser.ARRAY_NAMES for i in range(8, 0, -1) for j in range(8, 0, -1)]  # ordine del file dichiarato nel docstring
def zcols(mode):
    names = list(zhang2026.MUSCLE_KEYS)
    return [{"sensor": i + 1, "muscle": names[i] if mode == "anatomical" else None, "raw_fs_hz": 2000.0} for i in range(8)]

S = ninapro_std
def varianti():
    """(dataset, variante, dizionario del montaggio)."""
    yield "camargo2021", "unica", d(camargo.build_montage_metadata(1, "d"))
    yield "capgmyo", "unica", d(capgmyo.build_montage_metadata(1))
    yield "csl_hdemg", "unica", d(csl_hdemg.build_montage_metadata(1, 1))
    yield "emg2pose", "sinistro", d(emg2pose.build_montage_metadata("u", "s", "left"))
    yield "emg2pose", "destro", d(emg2pose.build_montage_metadata("u", "s", "right"))
    yield "emg2qwerty", "unica (due polsi)", d(emg2qwerty.build_montage_metadata("u", "s"))
    yield "grabmyo", "unica", d(grabmyo.build_montage_metadata(1, 1))
    yield "hyser", "unica", d(hyser.build_montage_metadata(HY, 1, 1, "x"))
    yield "ninapro_db10", "normodotati 8+4", d(ninapro_db10.build_montage_metadata(10, 12))
    yield "ninapro_db10", "elettrodo 8 mancante 7+4", d(ninapro_db10.build_montage_metadata(24, 11))
    yield "ninapro_db10", "7 prossimali senza angoli", d(ninapro_db10.build_montage_metadata(39, 11))
    yield "ninapro_db10", "amputati 8+4", d(ninapro_db10.build_montage_metadata(101, 12))
    yield "ninapro_db10", "amputato 7+4", d(ninapro_db10.build_montage_metadata(115, 11))
    yield "ninapro_db10", "amputato 8+0", d(ninapro_db10.build_montage_metadata(108, 8))
    yield "ninapro_db2", "unica", d(S.build_montage_metadata(S.DB2, 1, "r"))
    yield "ninapro_db3", "amputati (tutti)", d(S.build_montage_metadata(S.DB3, 1, ""))
    yield "ninapro_db4", "unica", d(S.build_montage_metadata(S.DB4, 1, "r"))
    yield "ninapro_db5", "unica (due Myo)", d(ninapro_db5.build_montage_metadata(1, "r"))
    yield "ninapro_db6", "colonne 8-9 non valide", d(ninapro_db6.build_montage_metadata(1, 1, 1), [True] * 8 + [False] * 2 + [True] * 6)
    yield "ninapro_db7", "normodotati", d(S.build_montage_metadata(S.DB7, 1, "r"))
    yield "ninapro_db7", "amputati", d(S.build_montage_metadata(S.DB7, 21, "l"))
    yield "ninapro_db8", "normodotati", d(ninapro_db8.build_montage_metadata(1))
    yield "ninapro_db8", "amputati, 3 colonne vuote", d(ninapro_db8.build_montage_metadata(11), [True] * 13 + [False] * 3)
    yield "putemg", "unica", d(putemg.build_montage_metadata(1, "sequential", "t"))
    for mode in zhang2026.MODES:
        yield "zhang2026", mode, d(zhang2026.build_montage_metadata("x", mode, zcols(mode), Chirality.RIGHT))

def aset(montage):
    lay = cc.layout_from_montage(montage)
    return lay, cc.attention_sets(lay, K)

def regola(t, off, n):
    """Lista degli insiemi di vicini secondo la regola del codice, riscritta qui."""
    out = []
    for i in range(off, off + n):
        v = set()
        for c in range(1, min(5, t["index"].shape[1])):
            j = int(t["index"][i, c]) - off
            if int(t["pair_type"][i, c]) in (cc.PAIR_RING, cc.PAIR_GRID) and abs(float(t["dist"][i, c]) - 1) <= 1e-5 and 0 <= j < n and j != i - off:
                v.add(j)
        out.append(v)
    return out

def matrice(t, off, n, avail=None, g=(0.5, 0.5)):
    """Matrice W del mixer (uscita = W x) misurata con un impulso per canale; n impulsi = n campioni."""
    m = SpatialMixer().double()
    with torch.no_grad():
        m.gain.copy_(torch.atanh(torch.tensor(g, dtype=torch.float64)))
        a = torch.ones(n, n, dtype=torch.bool) if avail is None else torch.as_tensor(avail)[:, None].expand(n, n)
        return m(torch.eye(n, dtype=torch.float64), a, t, off).numpy()

def fisici(lay):
    """Oracolo indipendente da attention_sets: vicini a un passo dagli angoli / dalle righe e colonne; qc rispettato."""
    n = lay.n_channels; out = [set() for _ in range(n)]
    for g in np.unique(lay.group):
        ix = np.flatnonzero(lay.group == g); t = cc.TOPOLOGIES[lay.topology[ix[0]]]
        if t == "sparse": continue
        if t == "ring":
            a = np.degrees(lay.ring_angle[ix]); D = np.abs((a[:, None] - a[None] + 180) % 360 - 180)
            p = D[D > 1e-6].min() if len(ix) > 1 else np.nan
            near = np.abs(D - p) < 1e-3 * p
        else:
            rc = lay.grid_rc[ix]; near = np.abs(np.abs(rc[:, None] - rc[None]).sum(-1) - 1) < 1e-6
        for x, i in enumerate(ix):
            if lay.qc_valid[i]:
                out[i] = {int(j) for y, j in enumerate(ix) if near[x, y] and lay.qc_valid[j]}
    return out
