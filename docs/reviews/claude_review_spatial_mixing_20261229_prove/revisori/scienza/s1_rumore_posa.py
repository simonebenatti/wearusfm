"""Differenze appaiate di MAE macro (gradi) ed E_dyn fra bracci gia' misurati. Ingressi letti con git show / checkout, nessun ID utente in uscita.
Bootstrap come b684ed12: 10.000 repliche, utenti ordinati, PCG64 seme 20261221, percentile 2.5/97.5. IC condizionato ai checkpoint: NON contiene il rumore di training."""
import json, subprocess, numpy as np
REPO="/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet"
WT="/Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt/results/infra/"
def git(p): return json.loads(subprocess.run(["git","-C",REPO,"show",p],capture_output=True,check=True).stdout)
S="origin/claude/scaling-49046-ops-20261123:results/infra/"
def cells(d): return {k:v["analysis"]["groups"] for k,v in d["cells"].items()}
sc19=cells(git(S+"scaling_300m_20261104/continuation19618_20261106/evidence/pose-ridge/report.json"))
sc49=cells(git(S+"scaling_49046_20261118/evaluation/evidence/pose-ridge/report.json"))
tok=cells(json.load(open(WT+"tokenizer_evaluation_20261103/cpu_19618/final/report.json")))
con={a:json.load(open(WT+f"contrastive_targets_20261118/evaluation_19618_20261216/cn_cpu_recovery_20261217/{a}.json"))["cell"]["analysis"]["groups"] for a in("C0","CN","CR")}
p1=git("1b654a91:results/infra/pose_mae_20261221/execution/p1.json")
acc=git("origin/codex/pose-p4-20261227:results/infra/real_pose_paired_20261216/execution/analysis/accumulators.json")
U=sorted(con["C0"]["all"]["mae_per_user"]); assert len(U)==15
D=180/np.pi
def mae(g,k="all"): return np.array([g[k]["mae_per_user"][u]["error_sum_rad"]/g[k]["mae_per_user"][u]["n_valid_elements"] for u in U])*D
def dyn(g):
    pu=g["dynamic"]["centered"]["per_user"]; k=lambda u:pu[u].get("sums",pu[u])
    return np.array([[k(u)["centered"],k(u)["vary"]] for u in U])
I=np.random.Generator(np.random.PCG64(20261221)).integers(0,15,(10000,15))
def ci(x): return np.percentile(x,[2.5,97.5])
def line(name,a,b,da=None,db=None,ka="all"):
    d=a-b; lo,hi=ci(d[I].mean(1)); s=f"{name:46s} dMAE {d.mean():+.3f} [{lo:+.3f};{hi:+.3f}] semi {(hi-lo)/2:.3f} sd_ut {d.std(ddof=1):.3f} rel {100*d.mean()/b.mean():+.2f}% mig {int((d<0).sum())}/15"
    if da is not None:
        ed=lambda z:z[...,0].sum(-1)/z[...,1].sum(-1)
        G=100*(1-ed(da)/ed(db)); B=100*(1-ed(da[I])/ed(db[I])); s+=f" | G {G:+.2f}% [{ci(B)[0]:+.2f};{ci(B)[1]:+.2f}]"
    print(s); return d
fm=np.array([p1["all"]["per_user"][u]["mae_deg"]["fm"] for u in U]); raw=np.array([p1["all"]["per_user"][u]["mae_deg"]["raw"] for u in U]); ema=np.array([p1["all"]["per_user"][u]["mae_deg"]["ema"] for u in U])
adyn=lambda k:np.array([[acc["centered"][k][u]["sums"]["centered"],acc["centered"][k][u]["sums"]["vary"]] for u in U])
print("livelli macro tutte le finestre (gradi), ridge salvo testa nativa")
for n,g in [("C0 19618",con["C0"]),("CN 19618",con["CN"]),("CR 19618",con["CR"]),("T100-G 19618",tok["T100-G"]),("30M 49046 ridge",sc49["T100-G-30M-natural"])]:
    print(f"  {n:20s} {mae(g).mean():.3f}  dinamiche {mae(g,'dynamic').mean():.3f}")
print(f"  30M 49046 nativa     {fm.mean():.3f}; T100-G ricalcolato identico: {np.array_equal(mae(tok['T100-G']),mae(sc19['T100-G-30M-natural']))}")
P=[("A CN-C0 19618",con["CN"],con["C0"]),("A CR-C0 19618",con["CR"],con["C0"]),("A CN-CR 19618",con["CN"],con["CR"]),("A C0-T100G storico 19618 (target cambiati)",con["C0"],tok["T100-G"]),
("B T100L-T100G 19618 (attivazione)",tok["T100-L"],tok["T100-G"]),("B T25L-T100L 19618 (finestra)",tok["T25-L"],tok["T100-L"]),
("B 300M nat - 30M 19618",sc19["T100-G-300M-natural"],sc19["T100-G-30M-natural"]),("B 300M nat - 30M 49046",sc49["T100-G-300M-natural"],sc49["T100-G-30M-natural"]),
("lettore 300M matched-nat 49046",sc49["T100-G-300M-matched"],sc49["T100-G-300M-natural"]),
("C dose 30M 49046-19618 ridge",sc49["T100-G-30M-natural"],sc19["T100-G-30M-natural"])]
R={}
for n,a,b in P: R[n]=line(n,mae(a),mae(b),dyn(a),dyn(b))
line("lettore nativa - ridge 30M 49046",fm,mae(sc49["T100-G-30M-natural"]),adyn("fm"),dyn(sc49["T100-G-30M-natural"]))
line("D FM nativa - TEMPONet grezza",fm,raw,adyn("fm"),adyn("raw")); line("D FM nativa - TEMPONet EMA",fm,ema,adyn("fm"),adyn("ema"))
x=np.array([d.mean() for n,d in R.items() if n.startswith("A")]); 
print("\nrumore fra bracci quasi uguali (gruppo A, 4 differenze non indipendenti): RMS dMAE %.3f gradi, max |d| %.3f"%(np.sqrt((x**2).mean()),abs(x).max()))
y=np.array([d.mean() for n,d in R.items() if n[0] in "AB"]); print("gruppi A+B: RMS %.3f, max %.3f"%(np.sqrt((y**2).mean()),abs(y).max()))
n=np.array([con["C0"]["all"]["mae_per_user"][u]["n_valid_elements"] for u in U]); i=n.argmin()
print(f"utente con meno supporto: {n[i]} angoli = {100*n[i]/n.sum():.2f}% degli angoli ma peso 1/15=6,67% nel macro")
for nme in R:
    d=R[nme]; print(f"  senza quell'utente {nme:46s} {np.delete(d,i).mean():+.3f} (con: {d.mean():+.3f}, suo {d[i]:+.3f})")
t=np.array([[d.std(ddof=1)] for n,d in R.items() if n[0] in "AB"]).ravel(); print(f"sd delle differenze per utente, coppie A+B: mediana {np.median(t):.3f}, max {t.max():.3f} -> semi-IC95 utenti ~ {1.96*np.median(t)/15**.5:.3f} / {1.96*t.max()/15**.5:.3f}")
print("soglie sul 14,1586: 0,30 gradi = %.2f%%; 2%% = %.3f gradi"%(100*.3/fm.mean(),.02*fm.mean()))
for sd in (.05,.09,.15): print(f"  sd di training per braccio {sd}: sd della differenza {sd*2**.5:.3f}; 2 sd = {2*sd*2**.5:.3f}")
