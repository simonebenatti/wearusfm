"""plugin: registra ogni _spatial_inputs della suite SPATIAL (guadagni, canali, campioni, coda, QC) e il riuscire della griglia."""
import math, atexit
from collections import Counter
import torch, wearusfm
from wearusfm.model import fm
C=Counter(); cur=[""]; o=fm.WearUsFM._spatial_inputs
def s(self, inp, visible):
    g=self.tokenizer.spatial_mixer.gain.detach(); p=self.tokenizer.patch_s
    tail=any(x.shape[-1]!=math.ceil(math.floor(x.shape[-1]/f/p+1e-9)*p*f-1e-9) for x,f in zip(inp.signals,inp.fs))
    C[(cur[0].split("::")[-1], "g_anello!=0" if g[0]!=0 else "g_anello=0", "g_griglia!=0" if g[1]!=0 else "g_griglia=0", f"campioni={len(inp.counts)}", f"canali={sorted(set(inp.counts))}", "coda" if tail else "senza coda", "mascherato" if visible is not None else "completo", "QC tutto valido" if bool(inp.qc_valid.all()) else "QC con scarti")]+=1
    return o(self, inp, visible)
fm.WearUsFM._spatial_inputs=s
def pytest_runtest_setup(item): cur[0]=item.nodeid
def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(wearusfm.__file__)
    for k,v in sorted(C.items()): terminalreporter.write_line(f"{v:4d} {k}")
