"""Ogni ricetta JSON serializzata nel repo passa per RunConfig e config_to_dict; stampa impronte per confrontare base e candidato."""
import json, hashlib, sys
from pathlib import Path
import wearusfm
from contrastive_prepare import config_from_dict
from wearusfm.training import run as R
print("#", wearusfm.__file__, file=sys.stderr)
n=0; salt=0
for p in sorted(Path("results").rglob("*config*.json")):
    if "spatial_mixing" in str(p): continue
    try: raw=json.loads(p.read_text())
    except Exception: continue
    if not (isinstance(raw,dict) and isinstance(raw.get("model"),dict) and "loader" in raw and "jepa" in raw): continue
    try: out=R.config_to_dict(config_from_dict(json.loads(p.read_text())))
    except Exception as e: print("ERR",p,type(e).__name__,str(e)[:80]); salt+=1; continue
    n+=1; print(p, hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16], "identica al file" if out==raw else "diversa dal file")
for nome,c in (("small",R.small_config()),("sanity",R.sanity_config()),("window1",R.with_window1_rules(R.sanity_config()))): print(nome, hashlib.sha256(json.dumps(R.config_to_dict(c)).encode()).hexdigest()[:16])
print("ricette lette",n,"non leggibili",salt)
