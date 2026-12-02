import sys, json, copy, tempfile
from pathlib import Path
C = Path(sys.argv[1]); sys.path.insert(0, str(C/"src")); sys.path.insert(0, str(C/"scripts"))
import contrastive_run as runner
import torch
policy = runner.RESUME_POLICY
cohort = {"initial_state_sha256": "a"*64, "calibration_sha256": "b"*64}
inputs = {"manifest": "c"*64}
prov = {"source_sha256": "d"*64, "cohort_sha256": "e"*64, "calibration_sha256": "b"*64, "input_sha256": inputs}
def base():
    release = {"stage": "training", "phase": "resume", "arm": "CN", "ddp_resume_policy": policy, "inputs": inputs,
               "source_sha256": "d"*64, "cohort_sha256": "e"*64, "calibration_sha256": "b"*64}
    summary = {"steps": 5000, "stopped": "max_steps", "world_size": 4,
               "contrastive": {"initial_sha256": "a"*64, "config": {"arm": "CN", "nce_weight": 0.1}, "provenance": copy.deepcopy(prov),
                               "final_student_sha256": "1"*64},
               "contrastive_resume_warmup": {"policy": policy, "checkpoint_step": None, "applied_before_update": None}}
    state = {"step": 5000, "world_size": 4, "ddp_resume_policy": policy, "rank_rng": [{}]*4, "student": {"w": torch.zeros(2)},
             "contrastive_initial_sha256": "a"*64, "contrastive_provenance": copy.deepcopy(prov),
             "config": {"max_steps": 5000, "contrastive": {"arm": "CN", "nce_weight": 0.1}},
             "contrastive_state": {"config": {"arm": "CN"}, "queue": {"last_step": 4999}}}
    return release, summary, state
def other_arm(r,s,t):
    for x in (s["contrastive"]["config"], t["config"]["contrastive"], t["contrastive_state"]["config"]): x["arm"]="CR"
def other_cohort(r,s,t):
    s["contrastive"]["provenance"]["cohort_sha256"]="9"*64; t["contrastive_provenance"]["cohort_sha256"]="9"*64
def other_cohort_initial(r,s,t):
    s["contrastive"]["initial_sha256"]="8"*64; t["contrastive_initial_sha256"]="8"*64
def no_marker_benchmark(r,s,t):
    del t["ddp_resume_policy"]; del s["contrastive_resume_warmup"]
def marker_ckpt_summary_legacy(r,s,t):
    del s["contrastive_resume_warmup"]
def summary_already_resumed(r,s,t):
    s["contrastive_resume_warmup"]={"policy": policy, "checkpoint_step": 5000, "applied_before_update": 5001}
def ckpt_step_5500(r,s,t):
    t["step"]=5500; t["contrastive_state"]["queue"]["last_step"]=5499
def summary_step_4500(r,s,t):
    s["steps"]=4500
def time_limit_stop(r,s,t):
    s["stopped"]="limite di tempo"
def stop_file(r,s,t):
    return "STOP"
def world_size_2(r,s,t):
    t["world_size"]=2
def other_source(r,s,t):
    s["contrastive"]["provenance"]["source_sha256"]="7"*64; t["contrastive_provenance"]["source_sha256"]="7"*64
def different_student_same_identity(r,s,t):
    t["student"]={"w": torch.ones(2)}   # another 5000 run of the same arm/cohort/source
def config_lambda_changed(r,s,t):
    t["config"]["contrastive"]["nce_weight"]=0.5; s["contrastive"]["config"]["nce_weight"]=0.5
def ckpt_config_maxsteps_576(r,s,t):
    t["config"]["max_steps"]=576
def release_policy_missing(r,s,t):
    del r["ddp_resume_policy"]
cases=[None, other_arm, other_cohort, other_cohort_initial, no_marker_benchmark, marker_ckpt_summary_legacy, summary_already_resumed,
       ckpt_step_5500, summary_step_4500, time_limit_stop, stop_file, world_size_2, other_source, different_student_same_identity,
       config_lambda_changed, ckpt_config_maxsteps_576, release_policy_missing]
for case in cases:
    r,s,t = base(); extra = case(r,s,t) if case else None
    d = Path(tempfile.mkdtemp(dir=sys.argv[2]))
    torch.save(t, d/"checkpoint.pt"); (d/"summary.json").write_text(json.dumps(s))
    if extra == "STOP": (d/"STOP").write_text("x")
    r.update(resume_checkpoint_sha256=runner.sha(d/"checkpoint.pt"), resume_summary_sha256=runner.sha(d/"summary.json"))
    try:
        runner.validate_resume(r, d, cohort); out="ACCEPTED"
    except ValueError as e: out="REFUSED: "+str(e)
    print(f"{case.__name__ if case else 'baseline':34s} {out}")
