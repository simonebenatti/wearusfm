"""Print the Mac submitter invocation for the two released replay jobs."""
import argparse
import re
import subprocess
import sys

from real_pose_paired.launch import PREPARER, REPO


CAMPAIGN = "pose_streaming_20261216"
IDS = {"checkout":"STREAM49-checkout-20261216", "replay":"STREAM49-replay-20261216"}
WORK = "/leonardo_work/IscrB_WearUsFM"


def command(stage, sha):
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("use the full published commit")
    replay = stage == "replay"
    script = "scripts/slurm/" + ("pose_streaming.sbatch" if replay else "campaign_checkout.sbatch")
    if subprocess.check_output(["git","show",f"{sha}:{script}"], cwd=REPO) != (REPO / script).read_bytes():
        raise ValueError("local sbatch differs from frozen commit")
    call = ["python3","scripts/submit_job.py","--id",IDS[stage],"--agente","gpt","--campagna",CAMPAIGN,
            "--gpu-ore","2" if replay else "0"]
    if replay:
        call += ["--dopo", IDS["checkout"]]
    export = f"ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha}"
    if replay:
        export += f",CODE_DIR={WORK}/wearusfm_campaigns/{CAMPAIGN},EXPECTED_SHA={sha}"
    log = f"{WORK}/wearusfm_runs/logs/{IDS[stage]}_%j.out"
    return call + ["--script-stdin",script,"--","--account=IscrB_WearUsFM","--nodes=1","--ntasks=1",
                   "--partition="+("boost_usr_prod" if replay else "lrd_all_serial"),
                   "--cpus-per-task="+("8" if replay else "4"), "--mem="+("32G" if replay else "2G"),
                   "--time="+("02:00:00" if replay else "00:05:00"),"--no-requeue",
                   "--export="+export,"--output="+log,"--error="+log] + (["--gres=gpu:1","--qos=normal"] if replay else [])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=list(IDS))
    cli.add_argument("sha")
    args = cli.parse_args()
    subprocess.run([sys.executable, str(PREPARER), str(REPO), args.sha, "--", *command(args.stage,args.sha)],
                   cwd=REPO, check=True)
