import sys, numpy as np, torch, wearusfm
assert "/review_spatial_20261229/wt/src" in wearusfm.__file__, wearusfm.__file__
from wearusfm.ingest import emg2pose, emg2qwerty, ninapro_std, hyser, csl_hdemg
from wearusfm.ingest.common import montage_to_dict
from wearusfm.data import virtual_montage as VM
from wearusfm.model import channel_codes as CC
from wearusfm.training import masking as MK
SPEC = MK.MaskSpec.d10_proposal(0.5)
def dic(m, valid=None): return montage_to_dict(m, [True]*m.n_channels if valid is None else valid)
def hy():
    lay=[(n,i,j) for n in hyser.ARRAY_NAMES for i in range(1,9) for j in range(1,9)]
    return dic(hyser.build_montage_metadata(lay,1,1,"x"))
def virt(shape,stride=1,bip=0.):
    s=VM.VirtualSpec(p=1.,p_bipolar=bip,shapes=(shape,),strides=(stride,))
    return VM.draw(hy(),np.ones(256,bool),s,np.random.default_rng(0)).montage
def montaggi():
    return {"emg2pose (anello 16)":dic(emg2pose.build_montage_metadata("u","s","left")),
     "emg2qwerty (2 anelli 16)":dic(emg2qwerty.build_montage_metadata("u","s")),
     "ninapro_db2 (anello 8 + 4 sparsi)":dic(ninapro_std.build_montage_metadata(ninapro_std.DB2,1,"right")),
     "hyser (4 griglie 8x8)":hy(),
     "csl_hdemg (griglia)":dic(csl_hdemg.build_montage_metadata(1,1)),
     "virtuale 4x4 passo 1":virt((4,4)),"virtuale 4x8 passo 1":virt((4,8)),"virtuale 4x4 passo 2":virt((4,4),2)}
def adiacenza(layout):
    """matrice (C,C) dei vicini a passo 1 come li seleziona SpatialMixer (colonne 1..4, k=8, dist 1), senza chiamarlo."""
    s=CC.attention_sets(layout,8); C=layout.n_channels; A=np.zeros((C,C),bool)
    for i in range(C):
        for c in range(1,min(5,s.index.shape[1])):
            j=s.index[i,c]
            if j>=0 and s.pair_type[i,c] in (CC.PAIR_RING,CC.PAIR_GRID) and abs(s.dist[i,c]-1)<=1e-5 and j!=i: A[i,j]=True
    return A
