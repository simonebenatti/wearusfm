import sys, time, math
from contextlib import nullcontext
from comune import *
t0=time.time()
root, man, pose = albero(QUI/"tmp/albero")
cfgs = dict(zip(("C0","SPATIAL"), configurazioni(pose)))
b = lotto(root, man, cfgs["C0"], ["emg2pose","ninapro_db2","capgmyo","camargo2021"])
print("batch: canali", b.counts, "patch", b.n_patches, "posa presente", [p is not None for p in b.pose])
def passo(cfg, n=1, wd=None):
    st = modello(cfg); te = make_teacher(st)
    opt = torch.optim.AdamW(st.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay if wd is None else wd)
    eng = ContrastiveRuntime(cfg.contrastive); eng.expected_datasets=tuple(sorted({r["dataset"] for r in b.rows}))
    st.train(); torch.manual_seed(777); hist=[]; first=None
    for k in range(n):
        for g in opt.param_groups: g["lr"]=R._lr_at(k,cfg)
        opt.zero_grad(set_to_none=True); eng.prepare(b,k); t=time.time()
        fail, met = R._accumulate_terms(None, st, te, [R._prepare(b,"cpu")], cfg, R.DistContext(), "cpu", nullcontext(), contrastive=eng)
        assert fail is None, fail
        dt=time.time()-t
        gr={m:p.grad.clone() for m,p in st.named_parameters() if p.grad is not None}
        gn=torch.nn.utils.clip_grad_norm_(st.parameters(), cfg.grad_clip); opt.step(); ema_update(te, st, cfg.jepa.ema_momentum); eng.commit()
        if k==0: first=dict(met=met,gr=gr,gn=float(gn),sd={m:v.clone() for m,v in st.state_dict().items()},te={m:v.clone() for m,v in te.state_dict().items()},rng=torch.get_rng_state())
        hist.append((met["total"],float(gn),dt,None if KEY not in gr else (gr[KEY].tolist(), st.state_dict()[KEY].tolist(), te.state_dict()[KEY].tolist())))
    return st,te,opt,first,hist
print("\n== (b) ordine e numero dei parametri")
nomi={}
for a,c in cfgs.items():
    m=modello(c); nomi[a]=[n for n,p in m.named_parameters() if p.requires_grad]
    print(a,"tensori",len(nomi[a]),"parametri",sum(p.numel() for p in m.parameters()),"primi",nomi[a][:3],"ultimi 4 (da",len(nomi[a])-4,")",nomi[a][-4:])
    print("  dtype gain:", dict(m.named_parameters()).get(KEY, torch.empty(0)).dtype if KEY in nomi[a] else "-", "| buffer nello state_dict:", [k for k in m.state_dict() if k not in dict(m.named_parameters())])
print("indice del gain:", nomi["SPATIAL"].index(KEY), "| tolto il gain l'ordine e' uguale:", [n for n in nomi["SPATIAL"] if n!=KEY]==nomi["C0"])
print("\n== (c) primo passo, percorso vero _accumulate_terms (posa + ancore + bracci contrastivi a peso 0), 30M, float32, dropout attivo")
_,_,_,A,ha=passo(cfgs["C0"]); _,_,opt,S,hs=passo(cfgs["SPATIAL"])
print("metriche uguali (tutte):", {k:v for k,v in A["met"].items() if not k.startswith('contrast_global')}=={k:v for k,v in S["met"].items() if not k.startswith('contrast_global')}, "totale", A["met"]["total"], S["met"]["total"])
print("generatore uguale dopo il passo:", torch.equal(A["rng"],S["rng"]))
print("insieme dei gradienti: C0", len(A["gr"]), "SPATIAL", len(S["gr"]), "solo SPATIAL:", set(S["gr"])-set(A["gr"]))
print("gradienti condivisi uguali bit per bit:", sum(torch.equal(A["gr"][k],S["gr"][k]) for k in A["gr"]), "su", len(A["gr"]))
print("norma globale C0 %.9g SPATIAL %.9g; gradiente del gain %s; quota del gain nella norma^2 %.3e"%(A["gn"],S["gn"],S["gr"][KEY].tolist(), float(S["gr"][KEY].square().sum())/S["gn"]**2))
d=[k for k in A["sd"] if not torch.equal(A["sd"][k],S["sd"][k])]; mx=max([float((A["sd"][k]-S["sd"][k]).abs().max()) for k in d] or [0])
print("dopo clip+AdamW+EMA: tensori condivisi diversi", len(d),"su",len(A["sd"]),"| scarto assoluto massimo %.3e contro lr del passo %.3e"%(mx,R._lr_at(0,cfgs["C0"])))
# senza clip attivo?
print("clip attivo al passo 0: C0", A["gn"]>1, "SPATIAL", S["gn"]>1)
print("\n== da dove arriva il gradiente del gain al passo 0")
from wearusfm.training.jepa import jepa_loss_terms
for testa in ("zero (vera)","non zero (0.01)"):
    st=modello(cfgs["SPATIAL"]); te=make_teacher(st); st.train(); torch.manual_seed(777)
    if testa!="zero (vera)":
        with torch.no_grad(): st.pose_head.out.weight.normal_(0,.01)
    m=R._prepare(b,"cpu"); t=jepa_loss_terms(st,te,m.inp,m.visible,cfgs["SPATIAL"].jepa,anchor_targets=m.anchor_targets,kinds=m.kinds,regions=m.regions,pose=m.pose)
    G=st.tokenizer.spatial_mixer.gain
    for nome,ks in (("posa",["pose"]),("ancore",[k for k in t.num if k not in("pose","jepa")])):
        l=sum(t.weight[k]*t.num[k]/t.den[k].clamp(min=1) for k in ks); g,=torch.autograd.grad(l,[G],retain_graph=True,allow_unused=False)
        print("  testa",testa,"| termine",nome,"peso",{t.weight[k] for k in ks},"grad gain",g.tolist())
print("\n== (d) gruppi dell'ottimizzatore")
print([(len(g["params"]),g["weight_decay"],g["lr"]) for g in opt.param_groups],"stato 0 forma",tuple(opt.state_dict()["state"][0]["exp_avg"].shape),"stato 1 forma",tuple(opt.state_dict()["state"][1]["exp_avg"].shape))
print("somma dei learning rate su 49046 passi: %.4f; fattore di solo decay sul gain: %.4f"%((s:=sum(R._lr_at(i,cfgs["SPATIAL"]) for i in range(49046))), math.prod(1-.05*R._lr_at(i,cfgs["SPATIAL"]) for i in range(49046))))
cum=0
for i in range(49046):
    cum+=R._lr_at(i,cfgs["SPATIAL"])
    if i+1 in (544,1962,5000,19618,39237,49046): print("  passo",i+1,"escursione massima indicativa |a| (somma dei lr) %.4f -> tanh %.4f"%(cum,math.tanh(cum)))
print("secondi per forward+backward: C0 %.2f SPATIAL %.2f (una misura, CPU)"%(ha[0][2],hs[0][2]))
print("tempo totale %.0f s"%(time.time()-t0))
