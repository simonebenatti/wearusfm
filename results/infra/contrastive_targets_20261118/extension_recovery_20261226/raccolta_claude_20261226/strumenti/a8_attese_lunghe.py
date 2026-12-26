# Le dodici attese sui dati piu' lunghe del tratto nuovo, con l'ora ricostruita all'indietro dall'ultimo record (10:00:02).
# Fra due validazioni si aggiungono 18,3 s ogni 500 passi: l'ora e' approssimata, piu' precisa vicino alla fine.
import csv
import sys
from datetime import datetime, timedelta
R = [(int(r["step"]), float(r["t_data_s"]), float(r["t_data_s_mean"]), float(r["t_step_s"])) for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")]
R = [r for r in R if r[0] >= 19619]
t = datetime(2026, 12, 17, 10, 0, 2); end = {}
for s, d, a, tot in reversed(R):
    end[s] = t; t -= timedelta(seconds=tot + (18.3 if s % 500 == 0 or s == 19619 else 0))
for s, d, a, tot in sorted(R, key=lambda r: -r[1])[:12]:
    print(s, round(d, 2), "media/max", round(a / d, 2), "inizio circa", (end[s] - timedelta(seconds=tot)).strftime("%H:%M:%S"))
