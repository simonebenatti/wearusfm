"""Only diagnostic observations from passed CE19 jobs. No classifier, CN score or decision."""
import gzip
import json
import hashlib
import math
from pathlib import Path
import sys
from release import eval19618_pose as P

def read(f):
    return json.loads(f.read_bytes())

def pin(f):
    b = f.read_bytes()
    return dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())

def check(root):
    jobs = read(root / "accounting.json")
    assert jobs["deployment"] == P._head() == "be9aef3169bc55926a33b9ab3bd73696f92c4ad4"
    assert len(jobs["jobs"]) == 9
    evidence = root / "analysis"
    g1 = read(evidence / "g1/g1.json")
    assert g1["status"] == "PASSED" and len(g1["verified_archives"]) == 6
    receipts = {}
    files = read(root / "products.json")
    assert set(files) == {"g1", "C0-pose", "C0-ridge", "CR-pose", "CR-ridge"}
    for cell, row in jobs["jobs"].items():
        if cell in ("CN-ridge", "pose-report"):
            assert row["state"] == "CANCELLED" and row["elapsed_s"] == 0
            continue
        if cell == "CN-pose":
            assert row["state"] == "TIMEOUT"
            assert not (root / "control" / cell / "passed.json").exists()
            continue
        assert (row["state"], row["exit"]) == ("COMPLETED", "0:0")
        if cell == "checkout":
            continue
        d = root / "control" / cell
        item = read(d / "passed.json")
        receipts[cell] = item
        assert item["binding"]["deployment"] == jobs["deployment"]
        assert item["binding"]["parents"] == g1["parents"]
        assert item["status"] == "PASSED" and item["slurm_job_id"] == row["job"]
        assert item["cell"] == cell and not (d / "failed.json").exists()
        assert item["spec"]["wall_s"] == row["wall_s"]
        for key, digest in item["dependencies"].items():
            assert pin(root / "control" / key / "passed.json") == digest
        for key, num in item["predecessors"].items():
            assert jobs["jobs"][key]["job"] == num
        assert files[cell] == {key: obj["sha256"] for key, obj in item["outputs"].items()}
        for name, metadata in item["outputs"].items():
            if name.endswith((".json", ".md")):
                assert pin((d / "metadata" if row["GPU"] else evidence / cell) / name) == metadata
    logs = read(root / "logs/raw.json")
    assert len(logs) == 14
    for name, identity in logs.items():
        data = gzip.decompress((root / "logs" / (name+".gz")).read_bytes())
        assert len(data) == identity["bytes"] and hashlib.sha256(data).hexdigest() == identity["sha256"]
    old, refs = P.history()
    measures = {}
    for arm in ("C0","CR"):
        fit = read(evidence / (arm+"-ridge") / "report.json")
        assert fit["gate"]["passed"] and read(evidence / (arm+"-ridge") / "timing.json") == fit["gate"]
        assert fit["inputs"]["receipt"]["sha256"] == receipts[arm + "-pose"]["outputs"]["receipt.json"]["sha256"]
        assert fit["runtime"]["code_sha"] == P._head()
        cell = fit["cell"]
        P._verify_cell(cell,arm,g1["parents"][arm]["checkpoint.pt"],old,refs)
        assert not cell["fit"]["selection"]["boundary_unresolved"]
        m = P._metrics(cell)
        users = list(cell["analysis"]["groups"]["dynamic"]["centered"]["per_user"].values())
        err, var = (math.fsum(r["sums"][k] for r in users) for k in ("centered", "vary"))
        assert math.isclose(err/var, m["E_dyn"],rel_tol=1e-12)
        derived = 1+m["variance_ratio"]-2*m["correlation"]*math.sqrt(m["variance_ratio"])
        assert math.isclose(derived, m["E_dyn"],rel_tol=1e-12)
        measures[arm]=m
    cn=root/"CN-pose"
    provenance=read(cn/"train_subset.npz.provenance.json")
    assert provenance["checkpoint_sha256"]==g1["parents"]["CN"]["checkpoint.pt"]
    assert provenance["code_sha"]==P._head()
    sha_list = (cn/"integrity-CN.txt").read_text().splitlines()
    for name in ("benchmark.json","train_subset.npz.provenance.json"):
        assert pin(cn/name)["sha256"]+"  "+name in sha_list
    assert provenance["cache_sha256"]+"  train_subset.npz" in sha_list
    structs=read(cn/"val_structure.json")
    for a in ("CN","CR"):
        for k in ("mask","target","std","pose_var","dim","has_head","n_recordings","meta_json"):
            assert structs[a][k+".npy"]==structs["C0"][k+".npy"]
        for k in ("lat","pred"):
            assert structs[a][k+".npy"]["header"]==structs["C0"][k+".npy"]["header"]
        assert structs[a]["config_json.npy"]["config_without_checkpoint"]==structs["C0"]["config_json.npy"]["config_without_checkpoint"]
    measures["T100-G"]=P._metrics(old["cells"]["T100-G"])
    return dict(diagnostic_only=True, official_report_available=False, missing="CN", metrics=measures,
                raw_CR_vs_C0_percent=100*(1-measures["CR"]["E_dyn"]/measures["C0"]["E_dyn"]),
                raw_C0_vs_history_percent=100*(1-measures["C0"]["E_dyn"]/measures["T100-G"]["E_dyn"]))

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
