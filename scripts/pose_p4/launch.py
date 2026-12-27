"""Only render the common Mac preparer's command for an approved release."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

REPO = Path(__file__).resolve().parents[2]
CAMPAIGN = "pose_p4_20261227"
PLAN = Path("results/infra") / CAMPAIGN / "plan.json"
PREPARER = "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py"
# Only administrative fields may change on release after review.
ADMIN = {"status", "review_commit", "simone_go", "p3_status"}
SPEC = "e3d6a446cf69a5d8a96391867f49898aebb9229b4d30513f0a1118c35339cf94"


def check(plan, sha, stage, receipts):
    spec = {k: v for k, v in plan.items() if k not in ADMIN}
    if hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() != SPEC:
        raise ValueError("P4 specification differs")
    if (plan["status"] != "released" or not re.fullmatch("[0-9a-f]{40}", plan["review_commit"] or "")
            or not (plan["simone_go"] or "").strip()
            or plan["p3_status"] not in ("verified", "explicitly_deferred")):
        raise ValueError("P4 awaiting review, decision on P3 and release")
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("full release SHA required")
    job = plan["stages"][stage]
    if set(receipts) != set(job["parents"]) or any(not re.fullmatch("[0-9a-f]{64}", x) for x in receipts.values()):
        raise ValueError("pass one receipt digest per completed parent")
    return job


def command(plan, sha, stage, receipts):
    job = check(plan, sha, stage, receipts)
    gpu = job["gpus"]
    work = Path(plan["work"])
    call = ["python3", "scripts/submit_job.py", "--id", job["id"], "--agente", "gpt",
            "--campagna", CAMPAIGN, "--gpu-ore", str(gpu*job["minutes"]/60)]
    if stage == "index":
        call.extend(["--dopo", plan["stages"]["checkout"]["id"]])
    script = "campaign_checkout" if stage == "checkout" else "pose_p4"
    call.extend(["--script-stdin", "scripts/slurm/"+script+".sbatch", "--", "--account=IscrB_WearUsFM",
                 "--partition=" + ("boost_usr_prod" if gpu else "lrd_all_serial"), "--nodes=1",
                 "--ntasks=1", "--no-requeue", f"--cpus-per-task={job['cpus']}",
                 f"--mem={job['mem_gib']}G", f"--time={job['minutes']}"])
    if gpu:
        call.extend(["--gres=gpu:1", "--qos=normal"])
    export = f"ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha}"
    if stage != "checkout":
        export += f",CODE_DIR={work}/wearusfm_campaigns/{CAMPAIGN},EXPECTED_SHA={sha},P4_STAGE={stage}"
        # Explicit value also when empty. No inherited list of digests.
        export += ",P4_PINS=" + ("+".join(k+":"+receipts[k] for k in job["parents"]) or "none")
    log = work / "wearusfm_runs/logs" / (job["id"]+"_%j.out")
    return call + ["--export="+export, "--output="+str(log), "--error="+str(log)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("sha")
    parser.add_argument("--receipt", action="append", default=[], metavar="PARENT=SHA256")
    args = parser.parse_args()
    pins = dict(s.split("=", 1) for s in args.receipt)
    if len(pins) != len(args.receipt):
        raise ValueError("duplicate receipt")
    plan = json.loads((REPO/PLAN).read_bytes())
    call = command(plan, args.sha, args.stage, pins)
    for path in (PLAN, Path(__file__).resolve().relative_to(REPO), Path(call[call.index("--script-stdin")+1])):
        if subprocess.check_output(["git", "show", f"{args.sha}:{path}"], cwd=REPO) != (REPO/path).read_bytes():
            raise ValueError(f"{path} differs from release")
    subprocess.run(["python3", PREPARER, str(REPO), args.sha, "--", *call], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
