import hashlib, subprocess, sys
from pathlib import PurePosixPath as P
repo=sys.argv[1]
def files(rev):
    out=subprocess.run(["git","-C",repo,"ls-tree","-r","--name-only",rev],capture_output=True,text=True,check=True).stdout.split()
    return out
def blob(rev,p):
    return subprocess.run(["git","-C",repo,"show",f"{rev}:{p}"],capture_output=True,check=True).stdout
def inv(rev):
    fs=files(rev)
    a=sorted([f for f in fs if f.startswith("src/wearusfm/") and f.endswith(".py")], key=lambda n:P(n).parts)
    b=sorted([f for f in fs if len(P(f).parts)==2 and f.startswith("scripts/contrastive_") and f.endswith(".py")], key=lambda n:P(n).parts)
    c=sorted([f for f in fs if len(P(f).parts)==3 and f.startswith("scripts/slurm/contrastive") and f.endswith(".sbatch")], key=lambda n:P(n).parts)
    names=a+b+c+["scripts/train_jepa.py","scripts/slurm/lib_code_dir.sh"]
    return {n:hashlib.sha256(blob(rev,n)).hexdigest() for n in names}, names
res={}
for rev in sys.argv[2:]:
    d,names=inv(rev)
    h=hashlib.sha256()
    for n in names: h.update(n.encode()+b"\0"+bytes.fromhex(d[n]))
    res[rev]=d
    print(rev,h.hexdigest(),len(names))
revs=sys.argv[2:]
for i in range(len(revs)-1):
    x,y=res[revs[i]],res[revs[i+1]]
    ch=sorted(n for n in set(x)|set(y) if x.get(n)!=y.get(n))
    print(revs[i],'->',revs[i+1],'changed',len(ch),ch)
