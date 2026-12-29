#!/usr/bin/env python3
"""Inserisce le due voci del 29/12 nel registro condiviso, senza toccare nient'altro.

Uso: python3 -I inserisci_voci_registro_20261229.py <registro> <sezione1.md> <sezione2.md>
La voce della sezione 1 va subito prima della riga «## 2) Problemi trovati»; quella della sezione 2 in fondo al file.
Si ferma se le bozze contengono ancora un segnaposto o se la forma non e' quella attesa.
"""
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    reg, p1, p2 = (Path(a) for a in sys.argv[1:4])
    t = reg.read_text(encoding="utf-8")
    s1 = p1.read_text(encoding="utf-8")
    s2 = p2.read_text(encoding="utf-8")
    confine = "\n## 2) Problemi trovati\n"
    controlli = [
        ("nessun segnaposto nelle bozze", "RIGA_" not in s1 and "RIGA_" not in s2),
        ("confine unico nel registro", t.count(confine) == 1),
        ("il registro finisce con una sola riga nuova", t.endswith("\n") and not t.endswith("\n\n")),
        ("una riga vuota prima del confine", t[: t.index(confine) + 1].endswith("\n\n")),
        ("la sezione 1 comincia con il titolo", s1.startswith("### 2026-12-29 | Claude | ")),
        ("la sezione 1 finisce con una riga vuota", s1.endswith("\n\n") and not s1.endswith("\n\n\n")),
        ("la sezione 2 comincia con una riga vuota e il titolo", s2.startswith("\n### 2026-12-29 | Claude | ")),
        ("la sezione 2 finisce con una sola riga nuova", s2.endswith("\n") and not s2.endswith("\n\n")),
        ("le voci non sono gia' nel registro", s1.splitlines()[0] not in t and s2.splitlines()[1] not in t),
    ]
    for nome, ok in controlli:
        print(("ok   " if ok else "NO   ") + nome)
    if not all(ok for _, ok in controlli):
        return 1
    i = t.index(confine) + 1
    nuovo = t[:i] + s1 + t[i:] + s2
    reg.write_text(nuovo, encoding="utf-8")
    print(f"righe prima {t.count(chr(10))}, dopo {nuovo.count(chr(10))}; aggiunte {nuovo.count(chr(10)) - t.count(chr(10))} "
          f"(sezione 1: {s1.count(chr(10))}, sezione 2: {s2.count(chr(10))})")
    lunghe = [n for n, r in enumerate((s1 + s2).splitlines(), 1) if len(r) > 132 and not r.startswith("### ")]
    print("righe delle voci oltre 132 caratteri (titoli esclusi):", len(lunghe))
    return 0


if __name__ == "__main__":
    sys.exit(main())
