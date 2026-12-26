# Statistiche dei tempi del job 110748 (C0-39237) dal TSV estratto da metrics.jsonl. Percentili: numpy, interpolazione lineare.
import csv, json, sys
import numpy as np
D = "/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/"
rows = list(csv.DictReader(open(D + "tempi_c0_39237.tsv"), delimiter="\t"))
step = np.array([int(r["step"]) for r in rows])
data = np.array([float(r["t_data_s"]) for r in rows]); mean = np.array([float(r["t_data_s_mean"]) for r in rows]); tot = np.array([float(r["t_step_s"]) for r in rows])
assert (np.diff(step) == 1).all() and step[0] == 1, "passi non consecutivi"
def st(x):
    return {"n": int(len(x)), "somma_s": round(float(x.sum()), 3), "media": round(float(x.mean()), 4), "mediana": round(float(np.median(x)), 4),
            "p95": round(float(np.percentile(x, 95)), 4), "p99": round(float(np.percentile(x, 99)), 4), "max": round(float(x.max()), 3)}
def blocco(m):
    d, a, t = data[m], mean[m], tot[m]
    return {"passi": [int(step[m][0]), int(step[m][-1])], "t_step_s": st(t), "t_data_s": st(d), "t_data_s_mean": st(a), "resto_s (t_step - t_data)": st(t - d),
            "passi con t_data oltre": {str(k): int((d > k).sum()) for k in (0.1, 1, 5, 10, 30, 60, 120, 300)},
            "secondi in passi con t_data oltre": {str(k): round(float(d[d > k].sum()), 1) for k in (0.1, 1, 10, 60, 300)},
            "passi con resto oltre": {str(k): int(((t - d) > k).sum()) for k in (2, 3, 5, 10, 30, 60)}}
new = step >= 19619; last400 = step > step[-1] - 400
out = {"ultimo_record": rows[-1], "record": len(rows), "padre 1-19618": blocco(step <= 19618), "nuovo 19619-fine": blocco(new), "ultimi 400": blocco(last400)}
json.dump(out, open(D + "statistiche_tempi.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ("nuovo 19619-fine", "ultimi 400")}, indent=1, ensure_ascii=False))
print("--- padre: ", json.dumps(out["padre 1-19618"]["t_step_s"]), json.dumps(out["padre 1-19618"]["t_data_s"]))
i = np.argsort(-data * new)[:25]
print("--- 25 attese piu' lunghe del tratto nuovo: passo, t_data max, t_data media, rapporto, t_step")
for j in sorted(i, key=lambda j: -data[j]): print(step[j], round(data[j], 2), round(mean[j], 2), round(mean[j] / data[j], 2), round(tot[j], 2))
k = np.argsort(-(tot - data) * new)[:15]
print("--- 15 passi col resto piu' lungo: passo, resto, t_data")
for j in sorted(k, key=lambda j: -(tot[j] - data[j])): print(step[j], round(tot[j] - data[j], 2), round(data[j], 3))
print("--- per 1.000 passi (da 19.619): inizio, somma t_step, somma t_data, n>10s, max")
for s in range(19619, step[-1] + 1, 1000):
    m = (step >= s) & (step < s + 1000); print(s, int(m.sum()), round(tot[m].sum(), 0), round(data[m].sum(), 0), int((data[m] > 10).sum()), round(data[m].max(), 1), "s/passo", round(tot[m].mean(), 3), "resto/passo", round((tot[m] - data[m]).mean(), 3))
