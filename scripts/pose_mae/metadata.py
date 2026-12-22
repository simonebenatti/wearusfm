"""Join the official emg2pose val conditions to the frozen paired windows."""
from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.trajectory_pose.panel import _anchor, _check, _verify


_KEY = ("user", "session", "stage", "side", "stem")
_RECORDINGS = {"User": 1618, "User-Stage": 332}


def _flag(value):
    token = value.strip().casefold()
    _check(token in {"true", "false", "1", "0"}, "invalid held-out flag")
    return token in {"true", "1"}


def _condition(row):
    _check(_flag(row["held_out_user"]), "validation must hold out the user")
    label = "User-Stage" if _flag(row["held_out_stage"]) else "User"
    # Official names are user and user_stage. Accept equivalent separators.
    token = row["generalization"].casefold().translate(str.maketrans("", "", "_-+ "))
    _check(token == label.casefold().replace("-", ""), "generalization disagrees with held-out flags")
    return label


def conditions(csv_path: Path, rows: list[dict]) -> tuple[np.ndarray, dict]:
    """Return one condition per cache row, counting recordings and windows separately."""
    manifest = _anchor("preflight/manifest.json")
    _check(rows == manifest["rows"], "window keys or order differ from preflight")
    pin = manifest["inputs"]["csv"]
    _check("bytes" in pin, "missing preflight CSV size")
    verified = _verify(csv_path, pin)
    content = csv_path.read_bytes()
    _check(hashlib.sha256(content).hexdigest() == verified["sha256"], "CSV changed after verification")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    fields = {"user", "session", "stage", "side", "filename", "moving_hand", "split",
              "held_out_user", "held_out_stage", "generalization"}
    header = reader.fieldnames or []
    _check(fields.issubset(header) and len(set(header)) == len(header), "invalid metadata columns")

    by_stem, other_users = {}, set()
    for row in reader:
        _check(row["split"] and row["user"], "missing split or user")
        if row["split"] != "val":
            other_users.add(row["user"])
            continue
        _check(all(row[k] for k in fields), "missing validation metadata")
        stem = Path(row["filename"]).stem
        _check(stem and stem not in by_stem, "missing or duplicate val stem")
        by_stem[stem] = dict(row, stem=stem, condition=_condition(row))

    users = {r["user"] for r in by_stem.values()}
    _check(len(users) == 15 and sorted(users) == manifest["users"], "validation users differ")
    _check(users.isdisjoint(other_users), "validation user present in another split")
    recordings = Counter(r["condition"] for r in by_stem.values())
    _check(recordings == _RECORDINGS, "validation recording counts differ by condition")
    records = manifest["records"]
    _check(len(records) == len(by_stem) and {r["stem"] for r in records} == by_stem.keys(),
           "recording identities differ from preflight")
    # moving_hand is archived per recording, not on the original window rows.
    for rec in records:
        match = by_stem[rec["stem"]]
        _check(all(rec[k] == match[k] for k in (*_KEY, "moving_hand")), "recording metadata mismatch")

    labels = []
    for row in rows:
        ri = row["recording"]
        _check(0 <= ri < len(records) and all(row[k] == records[ri][k] for k in _KEY),
               "window does not match recording")
        labels.append(by_stem[row["stem"]]["condition"])
    audit = dict(status="passed", csv=verified, users=len(users), split="val",
                 recordings=dict(recordings), windows=dict(Counter(labels)))
    return np.asarray(labels), audit
