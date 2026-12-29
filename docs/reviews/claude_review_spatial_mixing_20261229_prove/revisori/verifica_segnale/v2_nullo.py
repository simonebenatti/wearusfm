"""Cammino nullo del gain con torch.optim.AdamW vero (2.000 elementi indipendenti) e _lr_at del trainer; semi diversi da s7."""
import json, sys, numpy as np, torch; from types import SimpleNamespace as NS
import wearusfm; print(wearusfm.__file__); from wearusfm.training import run as R
C=json.load(open('results/infra/spatial_mixing_20261227/config_49046.json')); s=dict(C['schedule']); s['keep_checkpoints']=tuple(s['keep_checkpoints']); cfg=NS(lr=C['lr'],warmup_steps=C['warmup_steps'],schedule=R.Schedule(**s))
for rho in (0.,.5,.9):
    g=torch.Generator().manual_seed(123); p=torch.nn.Parameter(torch.zeros(2000,dtype=torch.float64)); o=torch.optim.AdamW([p],lr=1e-4,weight_decay=.05); a=torch.zeros(2000,dtype=torch.float64)
    for i in range(49046):
        a=rho*a+torch.randn(2000,generator=g,dtype=torch.float64); o.param_groups[0]['lr']=R._lr_at(i,cfg); p.grad=a*1e-4; o.step()
        if i+1 in (19618,49046): print(f'rho {rho} passo {i+1} |tanh a| 50/95/99%:',np.percentile(np.abs(np.tanh(p.detach().numpy())),[50,95,99]).round(4),flush=True)
