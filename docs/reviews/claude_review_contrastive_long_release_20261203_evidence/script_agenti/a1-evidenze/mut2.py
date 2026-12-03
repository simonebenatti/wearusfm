import copy, json, gzip, hashlib, runpy, tempfile, sys, shutil
from pathlib import Path
import contrastive_run as runner
from release import contrastive_long_binding as binding
from release import contrastive_long_evidence as E
from release import contrastive_long_jobs as J
from wearusfm.training import run as R
W=Path(sys.argv[1]); tmp=W/"tmp_mut2"; shutil.rmtree(tmp,ignore_errors=True); tmp.mkdir()
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=E.checked_json(E.CALIBRATION,E.CALIBRATION_SHA); rundir=E.CALIBRATION.parent/"calibration"
files=runpy.run_path(str(E.PROPOSAL/"prepare_recipes.py"))["candidate_files"]()
plan=json.loads((E.PROPOSAL/"plan.json").read_bytes())
print("== Q4a sei ricette")
for name,raw in files.items():
    arm,ep=name.split(".")[:2]
    cfg=runner.validate_recipe(json.loads(raw),"training",receipt,rundir)
    print(name, "sha==plan", hashlib.sha256(raw).hexdigest()==plan["config_sha256"][name], "validate_recipe OK", R.config_to_dict(cfg)["max_steps"], R.config_to_dict(cfg)["contrastive"]["arm"])
# cross: CN recipe validated declaring wrong endpoint? (arm/endpoint read from raw itself)
audit=tmp/"audit.json"; audit.write_bytes(gzip.decompress((E.ACCOUNTING.parent/"audit.json.gz").read_bytes()))
binding.require_binding=lambda root=None: {"review_commit":"b"*40,"reviewed_commit":"c"*40,"deployment_commit":"d"*40}
J.first_phase_pins=lambda out,archive,arm,b: {"resume_checkpoint_sha256":"e"*64,"resume_summary_sha256":"f"*64}
orig_sha=runner.sha
def build(cell):
    ctl=tmp/("ctl_"+cell); ctl.mkdir(exist_ok=True)
    cmd=J.cell_files(cell,{"review_commit":"b"*40},ctl,tmp/"out")
    rel=json.loads((ctl/"release.json").read_bytes())
    a={}; i=1
    while i<len(cmd):
        if cmd[i].startswith("--"):
            a.setdefault(cmd[i],[]).append(cmd[i+1]); i+=2
        else: i+=1
    return rel,a
def call(rel,a,**over):
    hist=json.loads((J.HISTORICAL/"benchmark_CN.job.json").read_bytes())
    phys={k:Path(hist["inputs"][k]["path"]) for k in ("manifest","scales","window_seconds","pose_stats")}
    pins={p:hist["inputs"][k]["sha256"] for k,p in phys.items()}
    runner.sha=lambda p: pins[Path(p)] if Path(p) in pins else orig_sha(p)
    bm={x.split("=",1)[0]:Path(x.split("=",1)[1]) for x in a["--benchmark-summary"]}
    kw=dict(release=rel,stage="training",config_path=Path(a["--config"][0]),input_paths=phys,
            calibration_path=Path(a["--calibration-report"][0]),time_limit_s=float(a["--time-limit-s"][0]),
            audit_path=audit,cohort_path=Path(a["--cohort"][0]),calibration_run_dir=Path(a["--calibration-run-dir"][0]),
            budget_path=Path(a["--measured-budget"][0]),benchmark_paths=bm)
    kw.update(over)
    return runner.validate_release(**kw)
print("== Q4b release costruite da cell_files, validate_release completo")
base={}
for cell in J.CELLS:
    rel,a=build(cell); base[cell]=(rel,a)
    c=call(rel,a); print(cell,"ACCETTATA", rel["time_limit_s"], rel["phase"])
rel0,a0=base["CN-19618"]
def M(name,mut_rel=None,**over):
    rel=copy.deepcopy(rel0)
    if mut_rel: mut_rel(rel)
    try: call(rel,a0,**over); print("ACCETTATO ",name)
    except (ValueError,KeyError,TypeError,OSError) as e: print("rifiutato ",name,"|",type(e).__name__,str(e)[:100])
print("== Q4c mutazioni su CN-19618")
M("sorgente", lambda r:r.update(source_sha256="a"*64))
M("audit sha", lambda r:r.update(audit_sha256="a"*64))
M("audit_sacct sha", lambda r:r["audit_sacct"].update(sha256="a"*64))
M("audit_sacct path", lambda r:r["audit_sacct"].update(path="x.json"))
M("calibrazione sha", lambda r:r.update(calibration_sha256="a"*64))
M("coorte sha", lambda r:r.update(cohort_sha256="a"*64))
M("braccio C0", lambda r:r.update(arm="C0"))
M("braccio CR", lambda r:r.update(arm="CR"))
M("fase initial", lambda r:r.update(phase="initial"))
M("ddp policy None", lambda r:r.update(ddp_resume_policy=None))
M("ddp policy altra", lambda r:r.update(ddp_resume_policy="x"))
M("budget sha", lambda r:r.update(measured_budget_sha256="a"*64))
M("budget_decision_pin", lambda r:r["budget_decision_pin"].update(bytes=1))
M("tetto 132", lambda r:r.update(approved_training_gpu_hours=132))
M("tetto 131.0 (float)", lambda r:r.update(approved_training_gpu_hours=131.0))
M("firma pin", lambda r:r["scientific_decision_pin"].update(sha256="a"*64))
M("review_pin", lambda r:r.update(review_pin="c"*40))
M("time release +1", lambda r:r.update(time_limit_s=r["time_limit_s"]+1))
M("time arg +1", time_limit_s=float(rel0["time_limit_s"]+1))
M("time arg None", time_limit_s=None)
M("world 2", lambda r:r.update(world_size=2))
M("workers 5", lambda r:r.update(workers_per_rank=5))
M("inputs scales", lambda r:r["inputs"].update(scales="0"*64))
M("campaign assente", lambda r:r.pop("campaign"))
M("campaign altra", lambda r:r.update(campaign="x"))
M("status", lambda r:r.update(status="APPROVED_FOR_PREPARATION"))
M("config_sha", lambda r:r.update(config_sha256="a"*64))
M("config path = CN.5000", config_path=Path(base["CN-5000"][1]["--config"][0]))
cr=Path(a0["--benchmark-summary"][2].split("=")[1])
M("benchmark CN->CR", benchmark_paths={"C0":Path(a0["--benchmark-summary"][0].split("=")[1]),"CN":cr,"CR":cr})
M("benchmark mancante", benchmark_paths={"C0":cr,"CN":cr})
M("audit altro file", audit_path=E.ACCOUNTING)
M("calibration_path altro", calibration_path=E.COHORT)
M("calibration_run_dir vuota", calibration_run_dir=tmp)
M("budget_path altro", budget_path=E.DECISIONS)
M("cohort_path altro", cohort_path=E.CALIBRATION)
# firma/budget file content changed on disk (in memory constant paths)
d=tmp/"decisions.json"; dd=json.loads(E.DECISIONS.read_bytes()); dd["D-3"]["requested_gpu_hours"]=200; d.write_text(json.dumps(dd,indent=2)+"\n")
old=E.DECISIONS; E.DECISIONS=d; M("decisions.json modificato (rel con pin vecchio)"); 
M("decisions.json modificato (rel ripinnato)", lambda r:r.update(scientific_decision_pin=E.pin(d)) if False else r.update(scientific_decision_pin={"path":r["scientific_decision_pin"]["path"],"sha256":sha(d),"bytes":d.stat().st_size}))
E.DECISIONS=old
# binding failure
real=binding.require_binding
def nob(root=None): raise ValueError("final Claude release review binding missing")
binding.require_binding=nob; M("binding assente"); binding.require_binding=real
