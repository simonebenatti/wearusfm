"""I mutanti 05, 20, 21, 28, 29, 33 cambiano qualcosa sugli insiemi costruiti davvero da attention_sets? Invarianti su montaggi veri, QC casuale e viste virtuali."""
import copy
import numpy as np, wearusfm
print("import", wearusfm.__file__)
from test_channel_codes import _dict
from wearusfm.data import virtual_montage as vm
from wearusfm.ingest import camargo, capgmyo, emg2pose, hyser
from wearusfm.model import channel_codes as cc
rng = np.random.default_rng(0)
lay = [(n, i, j) for n in hyser.ARRAY_NAMES for i in range(1, 9) for j in range(1, 9)]
base = {"emg2pose": emg2pose.build_montage_metadata("u", "s", "left"), "capgmyo": capgmyo.build_montage_metadata(1),
        "hyser": hyser.build_montage_metadata(lay, 1, 1, "x"), "camargo": camargo.build_montage_metadata(1, "d")}
base = {k: _dict(v) for k, v in base.items()}
def with_qc(m, p):
    m = copy.deepcopy(m)
    for g in m["groups"]:
        for c in g["channels"]: c["qc_valid"] = bool(rng.random() > p)
    return m
N = dict(casi=0, righe=0, unita_senza_tipo=0, se_stesso_oltre_col0=0, fuori_montaggio=0, scartato_fra_i_vicini=0, scartato_con_vicini=0, griglia_any_diverso_da_all=0, minore_di_1=0, distanza1_oltre_col4=0)
def check(m):
    l = cc.layout_from_montage(m); s = cc.attention_sets(l, 8); n = l.n_channels
    N["casi"] += 1; N["righe"] += n
    unit = np.abs(s.dist - 1) <= 1e-5; metric = np.isin(s.pair_type, (cc.PAIR_RING, cc.PAIR_GRID))
    ix, me = s.index[:, 1:], np.arange(n)[:, None]; real = ix >= 0
    N["unita_senza_tipo"] += int((unit & ~metric).sum()); N["se_stesso_oltre_col0"] += int((ix == me).sum()); N["fuori_montaggio"] += int((ix >= n).sum())
    N["scartato_fra_i_vicini"] += int((real & ~l.qc_valid[np.where(real, ix, 0)]).sum()); N["scartato_con_vicini"] += int(real[~l.qc_valid].sum())
    g = s.pair_type[:, 1:5] == cc.PAIR_GRID; u = (unit & metric)[:, 1:5].any(1)
    N["griglia_any_diverso_da_all"] += int((u & g.any(1) & ~g.all(1)).sum())
    N["minore_di_1"] += int((metric & (s.dist < 1 - 1e-5)).sum()); N["distanza1_oltre_col4"] += int((unit & metric)[:, 5:].sum())
for p in (0., .1, .3, .7):
    for k, m in base.items():
        for _ in range(5): check(with_qc(m, p))
    spec = vm.VirtualSpec(p=1., p_bipolar=.5, shapes=((4, 8), (8, 4), (4, 4)), strides=(1, 2))
    for _ in range(60):
        src = with_qc(base["hyser"], p); qc = np.array([c["qc_valid"] for g in src["groups"] for c in g["channels"]])
        v = vm.draw(src, qc, spec, rng)
        if v is not None: check(v.montage)
print(N)
