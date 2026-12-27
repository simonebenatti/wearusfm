"""Render a single released CPU step via the Mac preparer. Never submit it."""
import argparse
import json
from pathlib import Path
import re
import subprocess


REPO = Path(__file__).resolve().parents[2]
CAMPAIGN = "pose_memory_20261227"
WORK = "/leonardo_work/IscrB_WearUsFM"
PLAN = Path("results/infra") / CAMPAIGN / "plan.json"
PREPARER = Path("/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py")
STAGES = {
    "checkout": dict(id="POSEMEM-checkout-20261227", after=None, cpus=4, gpus=0, mem_gib=2, minutes=5),
    "analysis": dict(id="POSEMEM-analysis-20261227", after="checkout", cpus=2, gpus=0, mem_gib=16, minutes=50),
}


def check_release(plan):
    if plan.get("status") != "released":
        raise ValueError("pose memory blocked until release after review")
    expected = dict(campaign=CAMPAIGN, work=WORK, partition="lrd_all_serial", stages=STAGES,
                    status="released", operator="2-TCN head launcher",
                    release_requires=["critico_review", "simone_go"])
    if json.dumps(plan, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("unexpected campaign, resources or dependencies")


def command(plan, stage, sha):
    check_release(plan)
    if stage not in STAGES or not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("expected checkout or analysis and a full published commit")
    job = STAGES[stage]
    script = "campaign_checkout.sbatch" if stage == "checkout" else "pose_memory.sbatch"
    args = ["python3", "scripts/submit_job.py", "--id", job["id"], "--agente", "gpt",
            "--campagna", CAMPAIGN, "--gpu-ore", "0"]
    export = f"ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha}"
    if job["after"]:
        args += ["--dopo", STAGES[job["after"]]["id"]]
        export += f",CODE_DIR={WORK}/wearusfm_campaigns/{CAMPAIGN},EXPECTED_SHA={sha}"
    log = f"{WORK}/wearusfm_runs/logs/{job['id']}_%j.out"
    return [*args, "--script-stdin", "scripts/slurm/" + script, "--",
            "--account=IscrB_WearUsFM", "--partition=" + plan["partition"], "--nodes=1",
            "--ntasks=1", f'--cpus-per-task={job["cpus"]}', f'--mem={job["mem_gib"]}G',
            f'--time={job["minutes"]}', "--no-requeue", "--export=" + export,
            "--output=" + log, "--error=" + log]


def preparer_args(stage, sha):
    call = command(json.loads((REPO / PLAN).read_bytes()), stage, sha)
    script = Path(call[call.index("--script-stdin") + 1])
    for path in (PLAN, Path(__file__).resolve().relative_to(REPO), script):
        blob = subprocess.check_output(["git", "show", f"{sha}:{path}"], cwd=REPO)
        if blob != (REPO / path).read_bytes():
            raise ValueError(f"{path} differs from release {sha}")
    return ["python3", str(PREPARER), str(REPO), sha, "--", *call]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("code_sha")
    args = parser.parse_args()
    subprocess.run(preparer_args(args.stage, args.code_sha), cwd=REPO, check=True)


if __name__ == "__main__":
    main()
