"""Quali funzioni dei tre script modificati dal candidato sono cambiate rispetto al deploy del recupero?

Le letture su Leonardo hanno usato il checkout del recupero (a18fe524). Due funzioni usate li' (verified_parent e
check_final) stanno in contrastive_extension_jobs.py, che il candidato modifica: qui si confronta il testo di ogni
funzione nelle due versioni. Solo `git show`, nessuna scrittura.
Uso (dal worktree del revisore): python3 -B funzioni_identiche_20261229.py
"""
import ast
import subprocess

REC = "a18fe524e3d2d3c41497c6055db9ae61dbd884b5"
CAND = "79077c9f1a49cde5be995b886c30a81e4c5b17fb"
FILES = ("scripts/release/contrastive_extension_jobs.py", "scripts/release/contrastive_c0_inputs.py",
         "scripts/release/contrastive_c0_monitor.py")
USED = {"scripts/release/contrastive_extension_jobs.py": ("archive", "check_accounting", "receipt_for", "verified_parent",
                                                           "stage", "check_final", "recipe", "identity")}


def functions(commit, path):
    src = subprocess.check_output(["git", "show", f"{commit}:{path}"], text=True)
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.setdefault(node.name, ast.get_source_segment(src, node))
    return out


for path in FILES:
    old, new = functions(REC, path), functions(CAND, path)
    changed = sorted(n for n in set(old) & set(new) if old[n] != new[n])
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    print(path)
    print("  funzioni e classi: %d nel recupero, %d nel candidato" % (len(old), len(new)))
    print("  cambiate:", changed)
    print("  nuove:", added, "| tolte:", removed)
    for name in USED.get(path, ()):
        if name in old or name in new:
            print("  usata nelle letture, %s: %s" % (name, "identica" if old.get(name) == new.get(name) else "DIVERSA"))
        else:
            print("  usata nelle letture, %s: importata da un altro modulo (non definita qui)" % name)
