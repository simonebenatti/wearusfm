"""(f) riprese e caricamenti incrociati C0/SPATIAL col trainer vero; (h) appaiamento dei batch e dei generatori; (d) gain, EMA."""
import sys, shutil, traceback
from comune import *
from test_contrastive_runtime import _config
root, man, pose = albero(QUI/"tmp/albero")
D = QUI/"tmp/f"; shutil.rmtree(D, ignore_errors=True); D.mkdir(parents=True)
def cfg(sp, contr=True, steps=6):
    c = _config(pose, "C0"); c = R.with_wsd(c, 6, warmup_steps=2, keep_checkpoints=(3,)); 
    c = replace(c, max_steps=steps, batch_size=4, datasets=None, log_batch_origin=True, model=replace(c.model, window_ms=100., tokenizer_activation="gelu", muscle_dropout=.4, spatial_mixing=sp),
                jepa=replace(c.jepa, masked_loss_radius=0))
    return c if contr else replace(c, contrastive=None)
def corri(c, d, **k): return R.train(c, man, [root], D/d, log=lambda *_: None, **k)
def ck(d, n="checkpoint.pt"): return torch.load(D/d/n, weights_only=False)
def prova(nome, f):
    try: f(); print(f"  {nome}: ACCETTATO")
    except Exception as e: print(f"  {nome}: {type(e).__name__}: {str(e)[:260]!r}")
hashes = {}
import wearusfm.training.pairing as PP
vero = R._stage
def spia(batch, a, dev): hashes.setdefault(corrente[0], []).append(PP.batch_sha256(batch)); return vero(batch, a, dev)
corrente = [None]; R._stage = spia
for n, sp in (("C0", False), ("SP", True)):
    corrente[0]=n; corri(cfg(sp), n)
corrente[0]="C0 a tratti"; corri(cfg(False, steps=2), "C0t"); corri(cfg(False, steps=4), "C0t"); corri(cfg(False), "C0t")
R._stage = vero
print("== (h) batch (segnali, maschere, target, impronta sha256) per passo")
print("  C0 continuo == SPATIAL continuo:", hashes["C0"]==hashes["SP"], "| C0 continuo == C0 a tratti (2+2+2):", hashes["C0"]==hashes["C0 a tratti"], "| batch diversi fra loro:", len(set(hashes["C0"])), "su", len(hashes["C0"]))
a, s, t = ck("C0"), ck("SP"), ck("C0t")
for k in ("stream","data_signature","pose_stats_sha256"): print(f"  {k} uguale C0/SPATIAL:", a[k]==s[k])
print("  generatore torch (dropout del muscolo) dopo 6 passi: C0==SPATIAL", torch.equal(a["torch_rng"], s["torch_rng"]), "| C0==C0 a tratti", torch.equal(a["torch_rng"], t["torch_rng"]))
print("  C0 continuo e a tratti: pesi uguali bit per bit", all(torch.equal(a["student"][k], t["student"][k]) for k in a["student"]))
print("  configurazioni salvate: solo model.spatial_mixing", {k:v for k,v in s["config"].items() if v!=a["config"].get(k)}.keys(), set(s["config"]["model"])-set(a["config"]["model"]))
o=lambda d:[json.loads(l) for l in (D/d/"metrics.jsonl").read_text().splitlines()]
print("  metriche al passo 1 uguali (total, pose, log_rms):", [o("C0")[0][k]==o("SP")[0][k] for k in ("total","pose","log_rms")], "| al passo 2:", [o("C0")[1][k]==o("SP")[1][k] for k in ("total","pose","log_rms")])
print("== (d) gain e teacher"); print("  studente", s["student"][KEY].tolist(), "teacher", s["teacher"][KEY].tolist(), "| buffer copiati uguali", all(torch.equal(s["student"][k], s["teacher"][k]) for k in s["student"] if k.endswith(("fe_gain","centers"))))
print("== (f) riprese"); 
def riprendi(src, c, d): 
    (D/d).mkdir(); shutil.copyfile(D/src/"checkpoint_step0000003.pt", D/d/"checkpoint.pt"); return lambda: corri(c, d)
prova("ripresa SPATIAL da C0", riprendi("C0", cfg(True), "r1"))
prova("ripresa C0 da SPATIAL", riprendi("SP", cfg(False), "r2"))
prova("ripresa SPATIAL da SPATIAL (controllo)", riprendi("SP", cfg(True), "r3"))
prova("SPATIAL branch_from C0, braccio C0 contrastivo", lambda: corri(cfg(True), "b0", branch_from=D/"C0/checkpoint_step0000003.pt"))
for n, sp in (("C0n", False), ("SPn", True)): corri(cfg(sp, False), n)
prova("SPATIAL branch_from C0 (senza braccio contrastivo)", lambda: corri(cfg(True, False), "b1", branch_from=D/"C0n/checkpoint_step0000003.pt"))
prova("C0 branch_from SPATIAL (senza braccio contrastivo)", lambda: corri(cfg(False, False), "b2", branch_from=D/"SPn/checkpoint_step0000003.pt"))
prova("SPATIAL init_from C0 con la ricetta contrastiva", lambda: corri(cfg(True), "i0", init_from=D/"C0/checkpoint.pt"))
prova("SPATIAL init_from C0 (senza braccio contrastivo)", lambda: corri(cfg(True, False), "i1", init_from=D/"C0n/checkpoint.pt"))
prova("C0 init_from SPATIAL (senza braccio contrastivo)", lambda: corri(cfg(False, False), "i2", init_from=D/"SPn/checkpoint.pt"))
def congela(sp):
    c = R.with_spectral_branches(cfg(sp, False), ("psd",), weight=1.) if False else cfg(sp, False)
    return c
def gelo(sp, src):
    c = cfg(sp, False); st = WearUsFM(c.model)
    return lambda: R._load_frozen_encoder(st, c, D/src/"checkpoint.pt")
prova("_load_frozen_encoder SPATIAL da C0", gelo(True, "C0n")); prova("_load_frozen_encoder C0 da SPATIAL", gelo(False, "SPn")); prova("_load_frozen_encoder SPATIAL da SPATIAL (controllo)", gelo(True, "SPn"))
print("== (g) caricatori")
from wearusfm.harness import fm_features as FF, finetuning as FT, random_encoder as RE, channel_readout as CR
from wearusfm.model.pose_head import latent_mean
def sp_ck(conf=None, stato=None, n="x.pt"):
    x = ck("SPn"); 
    if conf is not None: x["config"]["model"].pop("spatial_mixing")
    if stato is not None:
        for k in ("student","teacher"): x[k].pop(KEY)
    torch.save(x, D/n); return str(D/n)
m = FF.load_model(str(D/"SPn/checkpoint.pt")); print("  FF.load_model su SPATIAL: mixer", m.tokenizer.spatial_mixer is not None, "gain", m.tokenizer.spatial_mixer.gain.tolist())
prova("FF.load_model su SPATIAL con la bandiera tolta dal config", lambda: FF.load_model(sp_ck(conf=1)))
prova("FF.load_model su SPATIAL con il gain tolto dai pesi", lambda: FF.load_model(sp_ck(stato=1)))
m2 = FF.load_model(sp_ck(1,1)); print("  FF.load_model con bandiera e gain tolti insieme: accettato, mixer", m2.tokenizer.spatial_mixer)
prova("FF.load_model sul checkpoint con proiettore contrastivo", lambda: FF.load_model(str(D/"SP/checkpoint.pt")))
prova("FF.load_model sul checkpoint C0 con proiettore contrastivo", lambda: FF.load_model(str(D/"C0/checkpoint.pt")))
prova("finetuning.build_classifier con proiettore contrastivo", lambda: FT.build_classifier(ck("SP"), "frozen", 3))
f = {r: FT.build_classifier(ck("SPn"), r, 3) for r in FT.REGIMES}
print("  finetuning.build_classifier su SPATIAL: gain", {r: x.encoder.tokenizer.spatial_mixer.gain.tolist() for r,x in f.items()}, "allenabile", {r: x.encoder.tokenizer.spatial_mixer.gain.requires_grad for r,x in f.items()})
from wearusfm.training.spectral_calibration import sha256_file
torch.manual_seed(0); ini = PP.state_sha256(WearUsFM(cfg(True, False).model).state_dict())
r, _ = RE.initial_teacher(D/"SPn/checkpoint.pt", reference_sha256=sha256_file(D/"SPn/checkpoint.pt"), seed=0, initial_sha256=ini)
print("  random_encoder.initial_teacher su SPATIAL: mixer presente, gain iniziale", r.tokenizer.spatial_mixer.gain.tolist())
# il gain cambia davvero le uscite di ogni lettore
from wearusfm.ingest import emg2pose as E2
from wearusfm.ingest.common import montage_to_dict as MD
mt = E2.build_montage_metadata("u","s","left"); w = np.random.default_rng(1).normal(size=(12, 2000, 16)).astype(np.float32); sub = np.array(["u"]*12)
def usc(g):
    with torch.no_grad(): m.tokenizer.spatial_mixer.gain.fill_(g); f["frozen"].encoder.tokenizer.spatial_mixer.gain.fill_(g)
    x = FF.extract_features(m, w, 2000., MD(mt,[True]*16), sub); y = CR.extract_channel_readouts(m, w, 2000., MD(mt,[True]*16), sub)
    z = f["frozen"](FT.PreparedWindows(w, sub, 2000., MD(mt,[True]*16)).batch([0,1],"cpu"))
    return x, y["pool"], y["local"], z.detach().numpy()
A, B = usc(0.), usc(.7)
for n, i in (("fm_features.extract_features",0),("channel_readout pool",1),("channel_readout local",2),("finetuning.Classifier",3)): print(f"  {n}: scarto relativo gain 0 -> 0,7 = {np.linalg.norm(A[i]-B[i])/np.linalg.norm(A[i]):.3g}")
print("  channel_readout pool == extract_features:", np.array_equal(B[0], B[1]))
print("== (b) lettori del layout DDP con numeri fissi")
from wearusfm.training import ddp_layout as DL
def lay(sp):
    c = configurazioni(pose)[sp]; mm = modello(c); off=0; mem=[]
    return [{"index":i,"dtype":str(p.dtype),"bytes":p.numel()*p.element_size(),"members":[{"id":i,"name":n,"offset":0,"numel":p.numel()}]} for i,(n,p) in enumerate(mm.named_parameters())]
prova("_check_production_layout C0 (270)", lambda: DL._check_production_layout(lay(0))); prova("_check_production_layout SPATIAL (271)", lambda: DL._check_production_layout(lay(1)))
