#!/usr/bin/env python3
"""Lettura LOCALE: c'e' nell'agente ssh un certificato a tempo valido adesso, e fino a quando? Usa la stessa funzione
dell'attesa (`aspetta_esito_job.py`). Non stampa seriali, chiavi o nomi; non contatta Leonardo."""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aspetta_esito_job as a  # noqa: E402

fino = a.certificato_valido_fino(None)
ora = datetime.now()
if fino is None:
    print(f"{ora:%Y-%m-%d %H:%M:%S}  nessun certificato ssh valido nell'agente")
    sys.exit(1)
print(f"{ora:%Y-%m-%d %H:%M:%S}  certificato ssh valido fino alle {fino:%Y-%m-%d %H:%M:%S} (mancano {(fino - ora).total_seconds() / 3600:.1f} ore)")
