"""Ricalcola i numeri della relazione dai file raccolti. Uso: python3 a1_esito.py <copia sul Mac del recupero> <copia sul Mac del tentativo fallito>."""
import csv, datetime as DT, gzip, hashlib, json, math, re, statistics as st, sys
from pathlib import Path
E = Path(__file__).resolve().parent.parent
R = Path(sys.argv[1]) / "contrastive-c0-recovery-20261226/runs/C0-39237"; V = Path(sys.argv[2])
leggi = lambda p: json.loads(p.read_text())
rec, fu, t = leggi(E / "ricevute/phase_receipt.json"), leggi(E / "ricevute/first_update.json"), (E / "letture/impronte_archivio_work.txt").read_text()
sha = {n: h for h, n in re.findall(r"^([0-9a-f]{64})  (\S+)$", t, re.M)}; byt = {n: int(b) for b, n in re.findall(r"^(\d+) (\S+)$", t, re.M)}
ok = sum(sha.get(n) == v["sha256"] and byt.get(n) == v["bytes"] for n, v in rec["files"].items())
print(f"archivio: {ok} file su {len(rec['files'])} uguali alla ricevuta; ricevuta {rec['status']}, errori {rec['errors']}; primo aggiornamento {fu['status']} al passo {fu['update']}")
s = [x.split("|") for x in (E / "letture/contabilita.txt").read_text().splitlines() if x.startswith("474") and x.count("|") == 10]
cpu = lambda x: int(re.search(r"cpu=(\d+)", x[9])[1]); gpu = lambda x: 4 if "gres/gpu=4" in x[9] else 0
for x in s: print(f"job {x[0]} {x[2]} {x[3]} {x[4]} -> {x[5]} -> {x[6]} ({x[8]} s): GPU-ore {int(x[8]) * gpu(x) / 3600:.4f}, ore locali {int(x[8]) * cpu(x) / 3600:.4f}")
p = [json.loads(x) for x in (E / "ricevute/progress.jsonl").open()]
print(f"progresso: {len(p)} righe, con allarmi {sum(x['alarm_count'] > 0 for x in p)}, errori di lettura {sum(x['read_error'] is not None for x in p)}, da {p[0]['last_observed_step']} a {p[-1]['last_observed_step']}, uscita {p[-1]['returncode']}")
k = next(x for x in p if x["last_observed_step"] > 33416); print(f"primo battito oltre 33.416: passo {k['last_observed_step']} dopo {k['elapsed_s']:.0f} s dall'avvio del monitor")
def tempi(f):
    r = list(csv.DictReader(f, delimiter="\t")); return [(int(x["step"]), float(x["t_data_s"]), float(x["t_step_s"])) for x in r]
nuovo = tempi(gzip.open(E / "analisi/tempi_19619_39237.tsv.gz", "rt")); vecchio = tempi(gzip.open(E.parent / "raccolta_claude_20261226/analisi/tempi_19619_33416.tsv.gz", "rt"))
for nome, x in (("recupero, tutto", nuovo), ("recupero fino a 33.416", [y for y in nuovo if y[0] <= 33416]), ("tentativo fallito", vecchio)):
    d, q = [y[1] for y in x], [y[2] for y in x]
    print(f"tempi {nome}: {len(x)} passi, {sum(q) / len(q):.3f} s per passo, attesa dati {sum(d):.1f} s ({100 * sum(d) / sum(q):.1f}%), attese oltre 1 s {sum(y > 1 for y in d)}, massima {max(d):.1f} s, resto {sum(b - a for a, b in zip(d, q)) / len(q):.3f} s per passo")
c = leggi(E / "analisi/confronto_110748.json")
print(f"record in comune {c['record_confrontati']} (19.619-{c['ultimo_passo_comune']}), grandezze {c['chiavi_confrontate']}, mai diverse {c['chiavi_mai_diverse']}, diverse {len(c['diverse'])}: " + ", ".join(f"{a} {b['max_diff_rel']:.1e}" for a, b in c["diverse"].items()))
h = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
print("file identici fra le due corse:", [n for n in ("fixed_eval_set.json", "pose_panel_set.json", "origin_sessions.json", "pose_provenance.json", "config.json") if h(R / n) == h(V / n)])
pan = {q["step"]: q for q in map(json.loads, (R / "pose_panel.jsonl").open())}; pv = {q["step"]: q for q in map(json.loads, (V / "pose_panel.jsonl").open())}
com = sorted(set(pan) & set(pv)); togli = lambda q: {a: b for a, b in q.items() if a != "elapsed_s"}
print(f"pannello di posa: {len(com)} controlli in comune ({com[0]}-{com[-1]}), identici {sum(togli(pan[x]) == togli(pv[x]) for x in com)}")
fe = {q["step"]: q for q in map(json.loads, (E / "run/fixed_eval.jsonl").open())}; g = {x: math.degrees(q["mae_rad"]) for x, q in pan.items()}; z = sorted(g)
print(f"pannello di posa sul train ({pan[z[0]]['n_windows']} finestre, {pan[z[0]]['n_users']} utenti), errore medio in gradi: {z[0]} {g[z[0]]:.2f}, {z[-1]} {g[z[-1]]:.2f}; media dei primi 5 {st.mean(g[x] for x in z[:5]):.2f}, degli ultimi 5 {st.mean(g[x] for x in z[-5:]):.2f}, minimo {min(g.values()):.2f} a {min(g, key=g.get)}")
print(f"pannello fisso, loss totale: {z[0]} {fe[z[0]]['total']:.4f}, {z[-1]} {fe[z[-1]]['total']:.4f}; media dei primi 5 {st.mean(fe[x]['total'] for x in z[:5]):.4f}, degli ultimi 5 {st.mean(fe[x]['total'] for x in z[-5:]):.4f}")
