"""Il controllo finale di GPT (_read_json_line + _check_update) su ogni riga vera scritta da 110748 dopo il passo 19.618."""
import sys, zlib, time
sys.path[:0] = ["src", "scripts"]
from release import contrastive_extension_readout as R
raw = open("/Users/simonebenatti/wearusfm_local/review_c0_recovery_20261227/metriche_nuove.raw", "rb").read()
i = raw.index(b"\x1f\x8b"); print("byte prima del gzip:", i)
z = zlib.decompressobj(31); data = z.decompress(raw[i:]); print("flusso completo:", z.eof, "| byte", len(data), "| totale col prefisso", len(data) + 294945365)
rows = data.split(b"\n"); assert rows.pop() == b"", "ultima riga tronca"
cfg = R.config_from_dict(R.recipe("C0", 39237)); obj = R.ContrastiveConfig(**cfg.contrastive)
t = time.time(); bad = []; ok = 0
for step, l in enumerate(rows, 19619):
    try: R._check_update(R._read_json_line(l + b"\n"), step, cfg, obj); ok += 1
    except Exception as e: bad.append((step, f"{type(e).__name__}: {e}"))
print("righe", len(rows), "passi", 19619, "-", 19618 + len(rows), "| accettate", ok, "| respinte", len(bad), bad[:5], "|", round(time.time() - t, 1), "s")
