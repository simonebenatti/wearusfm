"""30M vero (grad_checkpoint), jepa_losses con la ricetta (ancore 0,2, posa 1) su 3 finestre sintetiche (emg2pose 16 can. 2 kHz 2 s; griglia 128 a 1 kHz 1 s; emg2pose 1 s).
Tempo forward+backward, byte unici salvati dall'autograd, gradiente del gain e norma totale, a gain 0."""
from comune import *; import time, copy, resource
from wearusfm.training.jepa import JEPAConfig, jepa_losses, make_teacher
from wearusfm.model import anchor_targets as AT
from wearusfm.training import masking as MK
arg=sys.argv[1]; torch.manual_seed(0)
m=WearUsFM(fmcfg(spatial_mixing=arg!='C0'))
quali,fs,sec=('emg2pose','capgmyo','emg2pose'),(2000.,1000.,2000.),(2.,1.,1.)
inp,ms,lay=ingressi(quali,fs,1.); inp.signals=[segnale(c,int(f*s),f,i) for i,(c,f,s) in enumerate(zip(inp.counts,fs,sec))]
P=80; rng=np.random.default_rng(0); mk=dict(CFG['loader']['mask']); mk={k:tuple(v) if isinstance(v,list) else v for k,v in mk.items()}; spec=MK.MaskSpec(**mk)
vis=torch.from_numpy(np.concatenate([MK.generate_mask_regions(l,CC.anatomy_codes(q).compartment_weights.argmax(axis=1),int(s*40),P,False,spec,rng)[0] for l,q,s in zip(lay,ms,sec)]))
tg=[AT.anchor_targets(x.numpy(),f,min(450.,f/2),multiscale=True,rms_window_ms=100.,ms_fast_window_ms=125.) for x,f in zip(inp.signals,fs)]
S=3; pt=torch.randn(S,P,20,generator=torch.Generator().manual_seed(2)); pm=torch.zeros(S,P,20,dtype=torch.bool); pm[0]=True; pm[2,:40]=True
if arg=='testa': # come dopo i primi aggiornamenti: testa di posa non nulla
    m.pose_head.out.weight.data.normal_(0,.05,generator=torch.Generator().manual_seed(3))
cfg=JEPAConfig(**CFG['jepa']); te=make_teacher(m); m.train()
def passo():
    m.zero_grad(set_to_none=True); torch.manual_seed(5); t=time.perf_counter()
    l=jepa_losses(m,te,inp,vis,cfg,anchor_targets=tg,pose=(pt,pm)); a=time.perf_counter(); l['total'].backward(); return a-t,time.perf_counter()-a,l
passo(); R=[passo() for _ in range(3)]
print(arg,'forward s',[round(r[0],2) for r in R],'backward s',[round(r[1],2) for r in R],'loss',float(R[-1][2]['total']),'picco RSS GiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30,2))
gn=torch.sqrt(sum(p.grad.double().square().sum() for p in m.parameters() if p.grad is not None)); print('norma totale',float(gn),'fattore di clip',min(1,1/float(gn)))
if arg!='C0': print('grad gain',m.tokenizer.spatial_mixer.gain.grad.tolist())
# solo mixer+tokenizer: tempo e tensori salvati (byte unici per storage)
for rip in range(2):
    seen={}
    def pack(t): s=t.untyped_storage(); seen[s.data_ptr()]=s.nbytes(); return t
    from wearusfm.model.fm import zero_hidden_samples
    T=m.tokenizer; t0=time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        sg=m._spatial_inputs(inp,vis) if T.spatial_mixer is not None else zero_hidden_samples(inp.signals,inp.fs,vis,inp.counts,T.patch_s)
        t1=time.perf_counter(); o=T(sg,inp.fs)[0]
    t2=time.perf_counter(); o.sum().backward(); t3=time.perf_counter()
print(f'tokenizer da solo: ingressi {t1-t0:.3f} s, frontend+proj {t2-t1:.3f} s, backward {t3-t2:.3f} s, salvati {sum(seen.values())/2**20:.1f} MiB; segnale {sum(x.numel() for x in inp.signals)*4/2**20:.2f} MiB')
if arg=='testa': # gradiente separato per termine
    for k,peso in (('pose',1.),('ancore',.2)):
        m.zero_grad(); torch.manual_seed(5); l=jepa_losses(m,te,inp,vis,cfg,anchor_targets=tg,pose=(pt,pm))
        v=l['pose'] if k=='pose' else l['total']-l['pose']; v.backward(); print('grad gain dal termine',k,m.tokenizer.spatial_mixer.gain.grad.tolist())
