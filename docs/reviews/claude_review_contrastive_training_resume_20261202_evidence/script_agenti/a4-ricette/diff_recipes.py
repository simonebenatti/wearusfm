import json, sys, hashlib
from pathlib import Path
RIC=Path(sys.argv[1]); COH=Path(sys.argv[2]); CAL=Path(sys.argv[3])
def flat(d, p=""):
    out={}
    if isinstance(d, dict):
        for k,v in d.items(): out.update(flat(v, f"{p}.{k}" if p else k))
    else: out[p]=d
    return out
for f in sorted(RIC.glob("*.json")):
    arm=f.name.split(".")[0]
    a=flat(json.loads(f.read_text())); b=flat(json.loads((COH/f"{arm}.config.json").read_text()))
    keys=sorted(set(a)|set(b))
    d=[(k,b.get(k,"<assente>"),a.get(k,"<assente>")) for k in keys if a.get(k,"<x>")!=b.get(k,"<x>")]
    print(f.name, "campi:",len(a), "differenze:", d)
# cross-recipe differences
names=sorted(RIC.glob("*.json")); base=flat(json.loads(names[0].read_text()))
allk=set()
for f in names:
    x=flat(json.loads(f.read_text())); allk|={k for k in set(x)|set(base) if x.get(k)!=base.get(k)}
print("campi che variano fra le sei ricette:", sorted(allk))
cal=json.loads(CAL.read_text())
for f in names:
    c=json.loads(f.read_text())["contrastive"]
    print(f.name, c["arm"], repr(c["nce_weight"]), repr(c["rnc_weight"]), c["nce_weight"]==cal["weights"]["nce"], c["rnc_weight"]==cal["weights"]["rnc"])
