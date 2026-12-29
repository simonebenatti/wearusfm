import json, sys, numpy as np, torch
sys.path.insert(0,'/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt/tests/cpu')
torch.set_num_threads(1)
import wearusfm
print('wearusfm:', wearusfm.__file__); assert '/review_spatial_20261229/wt/src/' in wearusfm.__file__
from test_channel_codes import _dict
from wearusfm.ingest import capgmyo, emg2pose, csl_hdemg
from wearusfm.model import channel_codes as CC
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
CFG=json.load(open('/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt/results/infra/spatial_mixing_20261227/config_49046.json'))
def fmcfg(**kw):
    m=dict(CFG['model']); m['spectral_branches']=tuple(m['spectral_branches']); m.update(kw); return FMConfig(**m)
PICC=dict(dim=48,n_heads=4,k_latents=8,local_layers=1,backbone_layers=1,decoder_layers=1,grad_checkpoint=False)
def montaggi(quali=('emg2pose','capgmyo')):
    f={'emg2pose':lambda:emg2pose.build_montage_metadata('u','s','left'),'capgmyo':lambda:capgmyo.build_montage_metadata(1),'csl':lambda:csl_hdemg.build_montage_metadata(1,1)}
    return [_dict(f[q]()) for q in quali]
def segnale(c,n,fs,seme,rho=0.6):
    """rumore 20-450 Hz (adattato a Nyquist), componente comune fra canali con quota rho, MAD mediana 1"""
    from scipy import signal as S
    r=np.random.default_rng(seme); x=np.sqrt(rho)*r.normal(size=(1,n+int(fs)))+np.sqrt(1-rho)*r.normal(size=(c,n+int(fs)))
    x=S.sosfiltfilt(S.butter(4,[20,min(450,.45*fs)],btype='bandpass',fs=fs,output='sos'),x,axis=-1)[:,int(fs)//2:int(fs)//2+n]
    return torch.from_numpy((x/np.median(np.abs(x))).astype(np.float32))
def ingressi(quali=('emg2pose','capgmyo'),fs=(2000.,1000.),sec=1.,rho=.6):
    ms=montaggi(quali); lay=[CC.layout_from_montage(m) for m in ms]
    cod=CC.pack_codes([CC.anatomy_codes(m) for m in ms]); sets=CC.pack_attention_sets([CC.attention_sets(l,8) for l in lay])
    cnt=[l.n_channels for l in lay]
    return ModelInputs([segnale(c,int(f*sec),f,i,rho) for i,(c,f) in enumerate(zip(cnt,fs))],list(fs),codes_to_tensors(cod),sets_to_tensors(sets),cnt,torch.ones(sum(cnt),dtype=torch.bool)),ms,lay
