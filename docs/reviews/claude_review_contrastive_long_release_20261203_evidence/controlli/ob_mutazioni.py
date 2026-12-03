"""O-B: il lettore vero (prefix_gradients) contro copie alterate delle metriche del benchmark C0.
Sola lettura sul clone; le copie alterate stanno in una cartella temporanea."""
import json, math, struct, sys, shutil
from pathlib import Path

CLONE, TMP = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(CLONE / "scripts"))
from release import contrastive_long_readout as R

arm = "C0"
ref = R.BENCHMARK / arm / "metrics.jsonl"
pin = R.read(R.PROPOSAL / "estimate.json")["arms"][arm]["metrics_sha256"]
rows = [json.loads(l) for l in ref.read_text().splitlines()]

def ulp(x):
    return math.nextafter(x, math.inf)

def write(name, rs):
    p = TMP / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return p

def attempt(label, path, hash_=pin):
    try:
        out = R.prefix_gradients(path, ref, hash_)
        print(f"ACCETTATO  {label}: valori confrontati {out['values_compared']}")
    except Exception as exc:
        print(f"RIFIUTATO  {label}: {type(exc).__name__}: {str(exc)[:150]}")

def mutated(fn):
    rs = json.loads(json.dumps(rows))
    fn(rs)
    return rs

# riscrittura fedele: json.dumps(float) deve conservare i bit
attempt("copia riscritta senza modifiche", write("same.jsonl", rows))
attempt("file originale contro se stesso", ref)
attempt("file in crescita: 576 righe + 24 righe successive", write("grow.jsonl", rows + [dict(rows[-1], step=577 + i) for i in range(24)]))
def m(step, field, f): 
    def g(rs): rs[step - 1][field] = f(rs[step - 1][field])
    return g
attempt("1 ULP su grad_norm al passo 129 (primo dopo l'osservazione C0 a 128)", write("m1.jsonl", mutated(m(129, "grad_norm", ulp))))
attempt("1 ULP su grad_clip_factor al passo 257 (primo dopo l'osservazione C0 a 256)", write("m1b.jsonl", mutated(m(257, "grad_clip_factor", lambda v: math.nextafter(v, 0.0)))))
attempt("1 ULP su contrast_global_cos_rnc_base al passo 513", write("m2.jsonl", mutated(m(513, "contrast_global_cos_rnc_base", ulp))))
attempt("1 ULP su shared_grad_cos al passo 500", write("m3.jsonl", mutated(m(500, "shared_grad_cos", ulp))))
attempt("1 ULP su contrast_projector_grad_norm al passo 576 (ultimo)", write("m3b.jsonl", mutated(m(576, "contrast_projector_grad_norm", ulp))))
attempt("campo mancante al passo 300", write("m4.jsonl", mutated(lambda rs: rs[299].pop("contrast_projector_grad_norm"))))
attempt("campo in piu' al passo 301", write("m5.jsonl", mutated(lambda rs: rs[300].__setitem__("contrast_global_grad_nce", 0.5))))
p = TMP / "m6.jsonl"; rs = mutated(lambda rs: None); rs[9]["grad_clip_factor"] = float("nan"); p.write_text("".join(json.dumps(r) + "\n" for r in rs)); attempt("NaN al passo 10", p)
attempt("valore intero invece di float al passo 11", write("m7.jsonl", mutated(lambda rs: rs[10].__setitem__("grad_norm", 3))))
attempt("file troncato a 575 righe", write("m8.jsonl", rows[:575]))
attempt("righe 200 e 201 scambiate", write("m9.jsonl", rows[:199] + [rows[200], rows[199]] + rows[201:]))
attempt("riga 200 duplicata (passo ripetuto)", write("m9b.jsonl", rows[:200] + [rows[199]] + rows[200:]))
attempt("zero negativo al posto di un valore", write("m10.jsonl", mutated(m(40, "grad_norm", lambda v: -0.0))))
attempt("hash del benchmark diverso da quello fissato", ref, "0" * 64)
attempt("riferimento di un altro braccio (CN) con il pin di C0", write("cn.jsonl", [json.loads(l) for l in (R.BENCHMARK / "CN" / "metrics.jsonl").read_text().splitlines()]))
# conteggio per campo e tipo dei valori
cnt = {f: sum(f in r for r in rows) for f in R.FIELDS}
print("valori per campo:", cnt, "totale", sum(cnt.values()))
print("tipi non float nei campi confrontati:", sum(type(r[f]) is not float for r in rows for f in R.FIELDS if f in r))
