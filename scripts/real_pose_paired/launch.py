"""Render one ledger-backed submission. Printing a command never submits it."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
PLAN = Path("results/infra/real_pose_paired_20261216/plan.json")
PREPARER = Path("/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py")


def command(plan, stage, sha):
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("use the full published commit")
    job = plan["stages"][stage]
    work = Path(plan["work"])
    name = plan["campaign"]
    checkout = stage == "checkout"
    gpu = job["gpus"]
    script = "campaign_checkout.sbatch" if checkout else "real_pose_paired.sbatch"
    args = ["python3", "scripts/submit_job.py", "--id", job["id"], "--agente", "gpt",
            "--campagna", name, "--gpu-ore", str(gpu * job["minutes"] / 60)]
    if job["after"]:
        args.extend(["--dopo", plan["stages"][job["after"]]["id"]])
    args.extend(["--script-stdin", "scripts/slurm/" + script, "--",
                 "--account=IscrB_WearUsFM", "--partition=" + ("boost_usr_prod" if gpu else "lrd_all_serial"),
                 "--nodes=1", "--ntasks=1", f'--cpus-per-task={job["cpus"]}',
                 f'--mem={job["mem_gib"]}G', f'--time={job["minutes"]}', "--no-requeue"])
    if gpu:
        args.extend(["--gres=gpu:1", "--qos=normal"])
    export = f"ALL,CAMPAIGN={name},CAMPAIGN_SHA={sha}"
    if not checkout:
        export += f",CODE_DIR={work}/wearusfm_campaigns/{name},EXPECTED_SHA={sha},REALPOSE_STAGE={stage}"
    log = work / "wearusfm_runs/logs" / (job["id"] + "_%j.out")
    return [*args, "--export=" + export, "--output=" + str(log), "--error=" + str(log)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("code_sha")
    args = parser.parse_args()
    plan = json.loads((REPO / PLAN).read_text())
    call = command(plan, args.stage, args.code_sha)
    # A later report or receipt may advance the branch. All execution inputs must
    # still be exactly the released bytes when supplied to the Mac preparer.
    for path in [PLAN, Path(__file__).resolve().relative_to(REPO), Path(call[call.index("--script-stdin") + 1])]:
        blob = subprocess.check_output(["git", "show", f"{args.code_sha}:{path}"], cwd=REPO)
        if blob != (REPO / path).read_bytes():
            raise ValueError(f"{path} differs from release {args.code_sha}")
    subprocess.run([sys.executable, str(PREPARER), str(REPO), args.code_sha, "--", *call],
                   cwd=REPO, check=True)


if __name__ == "__main__":
    main()
