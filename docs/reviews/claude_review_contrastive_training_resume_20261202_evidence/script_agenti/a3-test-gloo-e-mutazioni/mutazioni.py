"""Mutation runner on the extracted tree (albero/). Restores each file after every mutation."""
import json
import os
import subprocess
import sys
from pathlib import Path

A = Path(__file__).resolve().parent
T = A / "albero"
PY = os.path.expanduser("~/.venvs/wearusfm-tok/bin/python")
DR = "src/wearusfm/training/ddp_resume.py"
RUN = "src/wearusfm/training/run.py"
CR = "scripts/contrastive_run.py"

M = [
    # ddp_resume.py
    ("D01 no python RNG restore", DR, '        random.setstate(rng["python_rng"])\n', ""),
    ("D02 no numpy RNG restore", DR, '        np.random.set_state(rng["numpy_rng"])\n', ""),
    ("D03 no torch CPU RNG restore", DR, '        torch.set_rng_state(rng["rng_torch_cpu"])\n', ""),
    ("D04 no CUDA RNG restore", DR, '            torch.cuda.set_rng_state(rng["rng_torch_device"], device)\n', "            pass\n"),
    ("D05 no deepcopy of runtime", DR, "isolated = copy.deepcopy(runtime)", "isolated = runtime"),
    ("D06 no zero_grad", DR, "        opt.zero_grad(set_to_none=True)\n", ""),
    ("D07 zero_grad keeps zero tensors", DR, "opt.zero_grad(set_to_none=True)", "opt.zero_grad(set_to_none=False)"),
    ("D08 no buffer restore", DR, "                    dest.copy_(saved)", "                    pass"),
    ("D09 boundary comparison removed", DR, 'if not before["grad_none"] or before != after:', "if False:"),
    ("D10 grad_none precondition removed", DR, 'if not before["grad_none"] or before != after:', "if before != after:"),
    ("D11 boundary omits optimizer", DR, '"optimizer": opt.state_dict(),\n', "\n"),
    ("D12 boundary omits contrastive state", DR, '"contrastive_state": serialized, ', ""),
    ("D13 boundary omits RNG", DR, '"anchor_targets_sha256": [m.anchor_targets for m in micros], **rng,', '"anchor_targets_sha256": [m.anchor_targets for m in micros],'),
    ("D14 boundary omits buffers", DR, '"student_buffers_sha256": dict(student.named_buffers()), "teacher_buffers_sha256": dict(teacher.named_buffers()),', ""),
    ("D15 after uses saved rng not fresh", DR, "input_digest, _rng(device))", "input_digest, rng)"),
    ("D16 no all-rank gather (local verdict)", DR, "    torch.distributed.all_gather_object(errors, failure)\n", "    errors[ctx.rank] = failure\n"),
    ("D17 receipt opened with w", DR, '.open("x")', '.open("w")'),
    ("D18 receipt write error swallowed", DR, '        failure = f"neutral DDP backward receipt: {exc}"', "        pass"),
    ("D19 receipt name without update", DR, 'f"ddp_resume_warmup.step{update:07d}.rank{ctx.rank}.json"', 'f"ddp_resume_warmup.rank{ctx.rank}.json"'),
    ("D20 update off by one", DR, "update = runtime.step + 1", "update = runtime.step"),
    ("D21 backward skipped", DR, "        failure, _ = backward(isolated)\n", "        failure = None\n"),
    ("D22 backward failure ignored", DR, "        failure, _ = backward(isolated)\n", "        _, _ = backward(isolated)\n        failure = None\n"),
    ("D23 receipt arm wrong", DR, '"arm": runtime.cfg.arm', '"arm": "C0"'),
    # run.py
    ("R01 never warm", RUN, "if contrastive_resume_warmup and restart_step == step and step > 0:", "if False:"),
    ("R02 warm on every step", RUN, "if contrastive_resume_warmup and restart_step == step and step > 0:", "if contrastive_resume_warmup and step > 0:"),
    ("R03 warm also on fresh start", RUN, "if contrastive_resume_warmup and restart_step == step and step > 0:", "if contrastive_resume_warmup and step == (restart_step or 0):"),
    ("R04 warm uses live runtime", RUN, "grad_diag=grad_diag, contrastive=isolated)", "grad_diag=grad_diag, contrastive=contrastive)"),
    ("R05 warm failure ignored", RUN, "                if failure is not None:\n                    reason, numerical_failure = f\"DDP resume warm-up failed: {failure}\", True\n                    break\n", ""),
    ("R06 warmed_update not recorded", RUN, "                warmed_update = step + 1\n", ""),
    ("R07 resume policy check removed", RUN, 'if resume_state is not None and resume_state.get("ddp_resume_policy") != (resume_policy if contrastive_resume_warmup else None):', "if False:"),
    ("R08 marker not written in checkpoint", RUN, '**({"ddp_resume_policy": resume_policy} if contrastive_resume_warmup else {}), **extra}', "**extra}"),
    ("R09 warm grad_diag forced False", RUN, "                                             grad_diag=grad_diag, contrastive=isolated)", "                                             grad_diag=False, contrastive=isolated)"),
    ("R10 distributed guard removed", RUN, "    if contrastive_resume_warmup and (not ctx.active or contrastive is None or contrastive.cfg.calibration_only):\n", "    if False:\n"),
    ("R11 restart_step always None", RUN, "    restart_step = step if resume_state is not None else None\n", "    restart_step = None\n"),
    # contrastive_run.py
    ("C01 validate_release policy check removed", CR, '    if release.get("ddp_resume_policy") != (RESUME_POLICY if stage == "training" else None):\n        raise ValueError("release DDP resume policy differs from the stage")\n', ""),
    ("C02 validate_release accepts policy on benchmark", CR, 'release.get("ddp_resume_policy") != (RESUME_POLICY if stage == "training" else None)', 'release.get("ddp_resume_policy") not in (RESUME_POLICY, None)'),
    ("C03 resume: release policy unchecked", CR, 'if (release.get("ddp_resume_policy") != RESUME_POLICY or state.get', "if (state.get"),
    ("C04 resume: checkpoint policy unchecked", CR, 'or state.get("ddp_resume_policy") != RESUME_POLICY\n', "\n"),
    ("C05 resume: summary warmup unchecked", CR, '                or summary.get("contrastive_resume_warmup") != initial or summary.get("world_size") != 4\n', '                or summary.get("world_size") != 4\n'),
    ("C06 resume: summary world unchecked", CR, ' or summary.get("world_size") != 4\n', "\n"),
    ("C07 resume: checkpoint arm unchecked", CR, '                or state.get("config", {}).get("contrastive", {}).get("arm") != release["arm"]\n', ""),
    ("C08 resume: queue arm unchecked", CR, '                or state.get("contrastive_state", {}).get("config", {}).get("arm") != release["arm"]\n', ""),
    ("C09 resume: provenance unchecked", CR, "                or c.get(\"provenance\") != provenance):", "                ):"),
    ("C10 resume: training block skipped", CR, '    if release["stage"] == "training":\n        initial =', '    if False:\n        initial ='),
    ("C11 resume: training block also on benchmark", CR, '    if release["stage"] == "training":\n        initial =', '    if True:\n        initial ='),
    ("C12 numeric profile same name both phases", CR, '"numeric_profile.resume19618" if stage == "training" and phase == "resume" else "numeric_profile"', '"numeric_profile"'),
    ("C13 numeric profile distinct on initial", CR, 'if stage == "training" and phase == "resume" else', 'if stage == "training" else'),
    ("C14 main never enables warmup", CR, "contrastive_resume_warmup=(a.stage == \"training\"))", "contrastive_resume_warmup=False)"),
    ("C15 provenance compares release inputs wrongly", CR, '"calibration_sha256": release["calibration_sha256"], "input_sha256": release["inputs"]}', '"calibration_sha256": release["calibration_sha256"], "input_sha256": release.get("inputs_unused")}'),
]

TESTS = ["tests/cpu/test_contrastive_training_warmup.py", "tests/cpu/test_contrastive_run.py"]


def run_tests(tag):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="src:scripts")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", f"--basetemp={A}/pt_mut/{tag}", *TESTS],
                       cwd=T, env=env, capture_output=True, text=True, timeout=1200)
    last = [l for l in p.stdout.splitlines() if l.strip()][-1:] or ["?"]
    return p.returncode, last[0]


def main():
    only = set(sys.argv[1:])
    results = []
    rc, line = run_tests("baseline")
    print("BASELINE", rc, line, flush=True)
    assert rc == 0
    for name, path, old, new in M:
        if only and name.split()[0] not in only:
            continue
        f = T / path
        orig = f.read_text()
        assert orig.count(old) == 1, (name, orig.count(old))
        f.write_text(orig.replace(old, new))
        try:
            rc, line = run_tests(name.split()[0])
        finally:
            f.write_text(orig)
        status = "KILLED" if rc != 0 else "SURVIVED"
        print(f"{status:9s} {name} :: {line}", flush=True)
        results.append({"mutation": name, "file": path, "status": status, "pytest": line})
        subprocess.run(["rm", "-rf", f"{A}/pt_mut/{name.split()[0]}"])
    (A / "mutazioni.json").write_text(json.dumps(results, indent=1))
    print("killed", sum(r["status"] == "KILLED" for r in results), "survived", sum(r["status"] == "SURVIVED" for r in results))


if __name__ == "__main__":
    main()
