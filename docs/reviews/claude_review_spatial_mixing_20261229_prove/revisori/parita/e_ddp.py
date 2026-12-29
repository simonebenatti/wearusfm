"""Gain nel grafo con soli montaggi sparsi / soli canali QC non validi; DDP vero a 2 processi gloo; controllo negativo (parametro fuori dal grafo)."""
import sys, time, traceback, warnings
from contextlib import nullcontext
from datetime import timedelta
from comune import *
from wearusfm.training.jepa import jepa_loss_terms
import torch.multiprocessing as mp

def aggiorna(cfg, b, ctx, passi=2, guasto=False):
    st = modello(cfg, torch.float64); te = make_teacher(st)
    if guasto:  # controllo negativo: il mixer salta del tutto quando non ci sono anelli o griglie
        M = st.tokenizer.spatial_mixer; vero = M.forward
        def salta(x, available, sets, offset):
            k = sets["pair_type"][offset:offset+len(x),1:5]
            from wearusfm.model.channel_codes import PAIR_RING, PAIR_GRID
            return vero(x, available, sets, offset) if bool(((k==PAIR_RING)|(k==PAIR_GRID)).any()) else x
        M.forward = salta
    w = R._ddp_wrap(st, cfg, ctx, "cpu") if ctx.active else None
    opt = torch.optim.AdamW(st.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    eng = ContrastiveRuntime(cfg.contrastive); st.train(); G=[]
    for k in range(passi):
        opt.zero_grad(set_to_none=True); eng.prepare(b, k)
        f, met = R._accumulate_terms(w, st, te, [R._prepare(b, "cpu", torch.float64)], cfg, ctx, "cpu", nullcontext(), contrastive=eng)
        assert f is None, f
        senza=[n for n,p in st.named_parameters() if p.grad is None]
        if KEY in dict(st.named_parameters()): G.append(st.tokenizer.spatial_mixer.gain.grad.tolist())
        g={n:p.grad.clone() for n,p in st.named_parameters() if p.grad is not None}
        torch.nn.utils.clip_grad_norm_(st.parameters(), cfg.grad_clip); opt.step(); ema_update(te, st, cfg.jepa.ema_momentum); eng.commit()
    return dict(G=G, senza=senza, total=met["total"], sd=st.state_dict(), g=g, find=None if w is None else w.find_unused_parameters)

def lavoro(rank, store, cfg, b, out, guasto):
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2, timeout=timedelta(seconds=40))
    try:
        try: r = aggiorna(cfg, L.split_batch(b, 2)[rank], R.DistContext(rank, 2, rank), guasto=guasto)
        except Exception as e: r = {"errore": f"{type(e).__name__}: {str(e)[:330]}"}
        torch.save(r, f"{out}.{rank}.pt")
        if "errore" in r: time.sleep(8); os._exit(0)  # l'altro processo deve finire di scrivere il suo errore
    finally: dist.destroy_process_group()

def ddp(cfg, b, nome, guasto=False):
    d = QUI/"tmp"; store = d/f"store_{nome}"; store.unlink(missing_ok=True)
    for r in range(2): (d/f"{nome}.{r}.pt").unlink(missing_ok=True)
    try: mp.spawn(lavoro, args=(str(store), cfg, b, str(d/nome), guasto), nprocs=2, join=True)
    except Exception as e: print("  spawn:", type(e).__name__, str(e)[:160].replace(chr(10)," "))
    return [torch.load(d/f"{nome}.{r}.pt", weights_only=False) if (d/f"{nome}.{r}.pt").exists() else {"errore": "processo interrotto senza esito"} for r in range(2)]

if __name__ == "__main__":
    root, man, pose = albero(QUI/"tmp/albero")
    c0, sp = configurazioni(pose, piccolo=True)
    c0, sp = (replace(c, model=replace(c.model, muscle_dropout=0.)) for c in (c0, sp))
    print("== un processo: autograd.grad(perdita totale, gain, allow_unused=False)")
    for nome, ds, qc in (("solo sparsi (camargo x2)", ["camargo2021"]*2, False), ("anello con tutti i canali QC non validi + sparso", ["emg2pose","camargo2021"], True),
                         ("solo anello, tutti QC non validi", ["emg2pose"]*2, "tutti"), ("solo anello (controllo)", ["emg2pose"]*2, False)):
        b = lotto(root, man, sp, ds)
        if qc: b.qc_valid[:b.counts[0] if qc is True else None] = False
        st = modello(sp, torch.float64); te = make_teacher(st); st.train()
        with torch.no_grad(): st.pose_head.out.weight.normal_(0, .01)
        m = R._prepare(b, "cpu", torch.float64)
        t = jepa_loss_terms(st, te, m.inp, m.visible, sp.jepa, anchor_targets=m.anchor_targets, kinds=m.kinds, regions=m.regions, pose=m.pose)
        loss = sum(t.weight[k]*t.num[k]/t.den[k].clamp(min=1) for k in t.num)
        g, = torch.autograd.grad(loss, [st.tokenizer.spatial_mixer.gain], allow_unused=False)
        print(f"  {nome}: perdita finita {bool(torch.isfinite(loss))}, gradiente {g.tolist()}")
    # rank 0: solo sparsi; rank 1: anello + griglia
    b = lotto(root, man, sp, ["camargo2021","camargo2021","emg2pose","capgmyo"])
    print("== DDP gloo, 2 processi, _ddp_wrap del trainer; processo 0 = soli sparsi, 2 passi")
    t=time.time(); rif = aggiorna(sp, b, R.DistContext()); r = ddp(sp, b, "sparsi")
    for k, x in enumerate(r): print(f"  processo {k}:", x.get("errore") or f"find_unused={x['find']} parametri senza gradiente={x['senza']} grad gain per passo={x['G']}")
    print("  un processo, stesso batch globale:", rif["G"])
    if "sd" in r[0]:
        print("  processi uguali bit per bit:", all(torch.equal(r[0]["sd"][k], r[1]["sd"][k]) for k in r[0]["sd"]),
              "| scarto massimo dei pesi dal processo singolo %.2e" % max(float((r[0]["sd"][k]-rif["sd"][k]).abs().max()) for k in rif["sd"]))
    print("== controllo negativo: mixer che salta i montaggi senza geometria (il gain esce dal grafo sul processo 0)")
    for k, x in enumerate(ddp(sp, b, "guasto", True)): print(f"  processo {k}:", x.get("errore") or ("nessun errore", x["G"]))
    print("== DDP, tutti e due i processi con soli sparsi")
    b2 = lotto(root, man, sp, ["camargo2021"]*4)
    for k, x in enumerate(ddp(sp, b2, "tuttisparsi")): print(f"  processo {k}:", x.get("errore") or f"grad gain {x['G']} gain dopo 2 passi {x['sd'][KEY].tolist()}")
    print("secondi %.0f" % (time.time()-t))
