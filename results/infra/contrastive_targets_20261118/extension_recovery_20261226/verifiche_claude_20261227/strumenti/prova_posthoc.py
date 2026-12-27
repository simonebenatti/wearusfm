"""La verifica del primo aggiornamento, richiamata a fase chiusa sugli stessi file che verify_phase accetta."""
import sys, tempfile, pathlib, json
sys.path[:0] = ["src", "scripts", "tests/cpu"]
import test_contrastive_extension_readout as T
with tempfile.TemporaryDirectory() as d:
    out = pathlib.Path(d)
    release, parent = T._phase(out, "C0", 39237, with_metrics=True)[:2]
    a = T.reader.verify_phase(out, "C0", 39237, release, parent)
    b = T.reader.verify_first_update(out, "C0", 39237, release, parent)
    print("fase chiusa:", a["status"], "| layout", a["O-A"]["updates"], "| primo aggiornamento a posteriori:", b["status"], b["O-A"]["updates"])
    print("file ddp e profili presenti:", sorted(p.name for p in out.glob("ddp_layout*rank0*")), sorted(p.name for p in out.glob("numeric*rank0*")))
