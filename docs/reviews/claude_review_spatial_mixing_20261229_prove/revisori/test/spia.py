"""plugin pytest: conta quante volte il codice del mixer viene toccato."""
import atexit
from wearusfm.model import fm, spatial_mixing
import wearusfm
N = {"init": 0, "inputs": 0}
_i = spatial_mixing.SpatialMixer.__init__; _s = fm.WearUsFM._spatial_inputs
def i(self): N["init"] += 1; _i(self)
def s(self, *a): N["inputs"] += 1; return _s(self, *a)
spatial_mixing.SpatialMixer.__init__ = i; fm.WearUsFM._spatial_inputs = s
def pytest_terminal_summary(terminalreporter): terminalreporter.write_line(f"SPIA {wearusfm.__file__} {N}")
