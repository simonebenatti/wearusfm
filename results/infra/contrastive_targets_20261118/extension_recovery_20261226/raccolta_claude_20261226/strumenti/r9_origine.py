# Sola lettura: per ogni passo del tratto nuovo, le 32 sessioni del batch (posizione in origin_sessions.json), nell'ordine dei ranghi.
import gzip, json, re, sys
p = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive-extension-20261216/C0/39237/metrics.jsonl"
pat = re.compile(rb'"origin": (\[\[.*?\]\])')
out = gzip.open(sys.stdout.buffer, "wt")
n = 0
with open(p, "rb") as f:
    f.seek(260000000)          # il tratto nuovo comincia oltre meta' del file: si salta la copia del padre
    f.readline()
    for line in f:
        m = re.match(rb'\{"step": (\d+),', line)
        s = int(m.group(1))
        if s < 19619: continue
        o = json.loads(pat.search(line).group(1).decode())
        assert len(o) == 32, (s, len(o))
        out.write("%d\t%s\n" % (s, " ".join(str(x[0]) for x in o))); n += 1
        if n == 1: sys.stderr.write("primo passo scritto %d\n" % s)
out.close()
sys.stderr.write("righe %d, ultimo passo %d\n" % (n, s))
