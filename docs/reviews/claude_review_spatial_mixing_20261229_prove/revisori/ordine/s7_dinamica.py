"""Contrazione del weight decay, massimo raggiungibile, e cammino nullo del gain con torch.optim.AdamW equivalente vettoriale e schedule vera (_lr_at)."""
from comune import *
from types import SimpleNamespace as NS
from wearusfm.training import run as R
s=dict(CFG['schedule']); s['keep_checkpoints']=tuple(s['keep_checkpoints']); sch=R.Schedule(**s); cfg=NS(lr=CFG['lr'],warmup_steps=CFG['warmup_steps'],schedule=sch); N=49046; wd=CFG['weight_decay']
lr=np.array([R._lr_at(i,cfg) for i in range(N)]); o=torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))],lr=1e-4,weight_decay=wd).defaults
print('AdamW default',{k:o[k] for k in ('lr','betas','eps','weight_decay')},'decay_start',sch.decay_start)
for n in (19618,N): print(n,'somma lr',round(lr[:n].sum(),4),'contrazione wd',round(float(np.prod(1-lr[:n]*wd)),4))
def cammino(gen,M=2000,coll=()):
    a=np.zeros(M); m=np.zeros(M); v=np.zeros(M); out={}
    for i in range(N):
        g=gen(i,a); a*=1-lr[i]*wd; m=.9*m+.1*g; v=.999*v+.001*g*g
        a-=lr[i]*(m/(1-.9**(i+1)))/(np.sqrt(v/(1-.999**(i+1)))+1e-8)
        if i+1 in (19618,39237,N): out[i+1]=np.abs(np.tanh(a)).copy()
    return out
# verifica dell'implementazione contro torch
p=torch.nn.Parameter(torch.zeros(1,dtype=torch.float64)); op=torch.optim.AdamW([p],lr=1e-4,weight_decay=wd); rr=np.random.default_rng(9); G=rr.normal(size=3000); a=m=v=0.
for i in range(3000):
    for q in op.param_groups: q['lr']=lr[i]
    p.grad=torch.tensor([G[i]],dtype=torch.float64); op.step(); g=G[i]; a*=1-lr[i]*wd; m=.9*m+.1*g; v=.999*v+.001*g*g; a-=lr[i]*(m/(1-.9**(i+1)))/(np.sqrt(v/(1-.999**(i+1)))+1e-8)
print('scarto dalla AdamW di torch dopo 3000 passi',abs(a-float(p.detach())))
r=np.random.default_rng(1); M=2000; ar=np.zeros(M)
def segno(i,a): return r.choice([-1.,1.],M)
def gauss(i,a): return r.normal(size=M)
def tstud(i,a): return r.standard_t(2.5,M)
def sparso(i,a): return r.normal(size=M)*(r.random(M)<.3)
def corr(i,a):
    global ar; ar=.9*ar+r.normal(size=M); return ar
def segnale_debole(i,a): return r.normal(size=M)+.05
q=lambda x:' '.join(f'{k}%={np.percentile(x,k):.4f}' for k in (50,90,95,99))+f' max={x.max():.4f}'
for nome,g in (('segno casuale',segno),('gaussiano',gauss),('t di Student 2,5',tstud),('presente nel 30% dei passi',sparso),('autocorrelato 0,9',corr),('segnale media/dev=0,05',segnale_debole)):
    for n,x in cammino(g).items(): print(f'{nome:28s} passo {n}: |tanh a| {q(x)}')
# salita massima con gradiente di segno costante
a=0.; seg={}
for i in range(N):
    a=a*(1-lr[i]*wd)+lr[i]
    for t in (.1,.3,.5,.9):
        if t not in seg and np.tanh(a)>=t: seg[t]=i+1
    if i+1 in (19618,N): print('gradiente sempre concorde, passo',i+1,'a',round(a,3),'tanh',round(float(np.tanh(a)),4))
print('primo passo a cui tanh raggiunge t:',seg)
