import json, shutil, subprocess, sys, os
A = sys.argv[1]
T = A + "/albero/src/wearusfm/training/"
M = {
 "M01_no_cpu_rng_restore": ("ddp_resume.py", '        torch.set_rng_state(rng["rng_torch_cpu"])\n', ''),
 "M02_no_numpy_restore": ("ddp_resume.py", '        np.random.set_state(rng["numpy_rng"])\n', ''),
 "M03_no_python_restore": ("ddp_resume.py", '        random.setstate(rng["python_rng"])\n', ''),
 "M04_no_deepcopy": ("ddp_resume.py", 'isolated = copy.deepcopy(runtime)', 'isolated = runtime'),
 "M05_no_zero_grad": ("ddp_resume.py", '        opt.zero_grad(set_to_none=True)\n', ''),
 "M06_two_backwards": ("ddp_resume.py", '        failure, _ = backward(isolated)\n', '        failure, _ = backward(isolated)\n        opt.zero_grad(set_to_none=True)\n        failure, _ = backward(copy.deepcopy(runtime))\n'),
 "M07_no_gather": ("ddp_resume.py", '    torch.distributed.all_gather_object(errors, failure)\n', '    errors[ctx.rank] = failure\n'),
 "M08_no_buffer_restore": ("ddp_resume.py", '                if not torch.equal(dest, saved):\n                    dest.copy_(saved)\n', '                pass\n'),
 "M09_no_boundary_check": ("ddp_resume.py", '    if not before["grad_none"] or before != after:\n', '    if False:\n'),
 "M10_boundary_without_optimizer_runtime": ("ddp_resume.py", '"optimizer": opt.state_dict(),\n        "contrastive_state": serialized, "prepared_runtime_sha256": transient,', '\n        '),
 "M11_no_backward_at_all": ("ddp_resume.py", '        failure, _ = backward(isolated)\n', '        failure = None\n'),
 "M12_warmup_without_contrastive": ("run.py", 'grad_diag=grad_diag, contrastive=isolated)', 'grad_diag=grad_diag, contrastive=None)'),
 "M13_warmup_also_fresh": ("run.py", 'restart_step == step and step > 0:', '(restart_step == step or step == 0):'),
 "M14_warmup_every_step": ("run.py", 'restart_step == step and step > 0:', 'step > 0:'),
 "M15_receipt_overwrite": ("ddp_resume.py", '.open("x")', '.open("w")'),
 "M16_ignore_backward_failure": ("ddp_resume.py", '        failure, _ = backward(isolated)\n', '        _f, _ = backward(isolated)\n        failure = None\n'),
 "M17_warmup_grad_diag_false": ("run.py", 'grad_diag=grad_diag, contrastive=isolated)', 'grad_diag=False, contrastive=isolated)'),
 "M18_no_break_on_failure": ("run.py", '                    reason, numerical_failure = f"DDP resume warm-up failed: {failure}", True\n                    break\n', '                    pass\n'),
 "M19_warmup_uses_eval_mode": ("ddp_resume.py", '        failure, _ = backward(isolated)\n', '        student.eval()\n        failure, _ = backward(isolated)\n        student.train()\n'),
}
names = sys.argv[2:] or list(M)
for name in names:
    f, old, new = M[name]
    shutil.copy(f"{A}/tools/ddp_resume.orig.py", T + "ddp_resume.py"); shutil.copy(f"{A}/tools/run.orig.py", T + "run.py")
    src = open(T + f).read()
    assert src.count(old) == 1, (name, src.count(old))
    open(T + f, "w").write(src.replace(old, new))
    shutil.rmtree(A + "/pt", ignore_errors=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "src:scripts:tests/cpu"}
    try:
        r = subprocess.run([os.path.expanduser("~/.venvs/wearusfm-tok/bin/python"), "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", f"--basetemp={A}/pt", "tests/cpu/test_contrastive_training_warmup.py"], cwd=A + "/albero", env=env, capture_output=True, text=True, timeout=400)
        out = r.stdout.strip().splitlines()
        res = "SOPRAVVIVE" if r.returncode == 0 else "RILEVATA"
        err = [l for l in r.stdout.splitlines() if l.startswith("E ") ][:3]
        print(name, res, out[-1] if out else "", "|", " ".join(e[:160] for e in err), flush=True)
    except subprocess.TimeoutExpired:
        print(name, "RILEVATA(timeout 400s)", flush=True)
shutil.copy(f"{A}/tools/ddp_resume.orig.py", T + "ddp_resume.py"); shutil.copy(f"{A}/tools/run.orig.py", T + "run.py")
