# Sola lettura: tempi di ogni record di metrics.jsonl. Legge la copia su WORK e ne ricalcola lo sha256 mentre scorre il file.
import hashlib, json, sys
p = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive-extension-20261216/C0/39237/metrics.jsonl"
h = hashlib.sha256()
out = sys.stdout
out.write("step\tt_data_s\tt_data_s_mean\tt_step_s\twindows\tskipped_sessions\tn_byte\n")
n = bad = 0
with open(p, "rb") as f:
    for line in f:
        h.update(line)
        n += 1
        try:
            r = json.loads(line.decode())
        except ValueError:
            bad += 1
            sys.stderr.write("riga %d non leggibile, %d byte\n" % (n, len(line)))
            continue
        out.write("%d\t%r\t%r\t%r\t%r\t%r\t%d\n" % (r["step"], r["t_data_s"], r.get("t_data_s_mean"), r["t_step_s"], r["windows"], r["skipped_sessions"], len(line)))
sys.stderr.write("righe %d, non leggibili %d, sha256 %s\n" % (n, bad, h.hexdigest()))
