"""Controlla il file della review con la stessa espressione e la stessa funzione del binding vero.

Uso: python controlla_blocco.py <file della review>
Non scrive nulla.
"""
import json
import sys
from pathlib import Path

CLONE = Path("/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/clone")
CANDIDATE = "d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545"
sys.path.insert(0, str(CLONE / "scripts"))
from release import contrastive_long_binding as B  # noqa: E402

raw = Path(sys.argv[1]).read_bytes()
text = raw.decode("utf-8")
blocks = B.BLOCK.findall(text)
expected = B.approved_block(CLONE, CANDIDATE)
print("fine riga CRLF presenti:", b"\r" in raw)
print("blocchi riconosciuti dall'espressione del binding:", len(blocks))
print("righe che iniziano con l'apertura del blocco:", sum(1 for line in text.splitlines() if line.startswith("```contrastive-long-release-review")))
print("occorrenze della stringa del tipo di blocco in tutto il file:", text.count("contrastive-long-release-review"))
ok = len(blocks) == 1 and json.loads(blocks[0]) == expected
print("blocco uguale a quello atteso dal binding:", ok)
stored = Path("/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/blocco_finale.txt").read_text()
print("blocco emesso da describe contenuto alla lettera nel file:", stored.strip() in text)
sys.exit(0 if ok else 1)
