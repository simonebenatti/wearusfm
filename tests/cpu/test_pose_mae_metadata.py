"""Synthetic metadata only. Never open the paired panel or its CSV."""
import csv
import hashlib
import json

import numpy as np
import pytest

from scripts.pose_mae import metadata


@pytest.fixture
def sample(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.csv"
    records, source = [], []
    for i in range(1950):
        unseen = i >= 1618
        rec = dict(user=f"p{i % 15:02d}", session=f"s{i // 30}", side="left",
                   stage="new" if unseen else "familiar", moving_hand="both")
        records.append(dict(rec, stem=f"r{i}"))
        source.append(dict(rec, filename=f"r{i}.hdf5", split="val", held_out_user=True,
                           held_out_stage=unseen, generalization="user_stage" if unseen else "user"))
    source.append(dict(source[0], split="train", user="other", held_out_user=False, generalization=""))
    rows = []
    for ri, start in [(1618, 0), (0, 0), (1618, 8000)]:
        row = dict(records[ri], recording=ri, start=start)
        del row["moving_hand"]
        rows.append(row)
    pin = {}
    manifest = dict(inputs={"csv": pin}, records=records, rows=rows,
                    users=sorted({r["user"] for r in records}))

    def anchor(name):
        assert name == "preflight/manifest.json"
        return manifest

    def freeze():
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=source[0].keys())
            writer.writeheader()
            writer.writerows(reversed(source))
        pin.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    monkeypatch.setattr(metadata, "_anchor", anchor)
    return path, source, manifest, freeze


def test_join_uses_record_identity_and_window_order(sample):
    path, source, manifest, freeze = sample
    source[1618].update(generalization="User-Stage", held_out_stage=1)
    source[0].update(filename="r0", held_out_stage="false")
    freeze()
    labels, audit = metadata.conditions(path, manifest["rows"])
    np.testing.assert_array_equal(labels, ["User-Stage", "User", "User-Stage"])
    assert audit["recordings"] == {"User": 1618, "User-Stage": 332}
    assert audit["windows"] == {"User": 1, "User-Stage": 2}
    assert audit["csv"] == manifest["inputs"]["csv"]
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("index,change,reason", [
    (-1, {"user": "p00"}, "another split"),
    (0, {"filename": "r1"}, "duplicate"),
    (0, {"held_out_user": False}, "hold out"),
    (0, {"held_out_stage": "unknown"}, "flag"),
    (0, {"generalization": "user_stage"}, "disagrees"),
    (0, {"held_out_stage": True, "generalization": "user_stage"}, "counts"),
    (3, {"moving_hand": "right"}, "metadata mismatch"),  # no windows here
    (0, {"session": "other"}, "metadata mismatch"),
    (0, {"stage": "other"}, "metadata mismatch"),
    (0, {"side": "right"}, "metadata mismatch"),
    (0, {"user": "p01"}, "metadata mismatch"),
])
def test_bad_csv_rejected_even_when_digest_matches(sample, index, change, reason):
    path, source, manifest, freeze = sample
    source[index].update(change)
    freeze()
    with pytest.raises(ValueError, match=reason):
        metadata.conditions(path, manifest["rows"])


def test_bad_window_join_or_order(sample):
    path, _, manifest, freeze = sample
    freeze()
    rows = manifest["rows"]
    with pytest.raises(ValueError, match="order"):
        metadata.conditions(path, rows[::-1])
    rows[0]["recording"] = 0
    with pytest.raises(ValueError, match="window does not match"):
        metadata.conditions(path, rows)


def test_digest_and_size_required(sample):
    path, _, manifest, freeze = sample
    freeze()
    path.write_bytes(path.read_bytes().replace(b"p01", b"p02"))
    with pytest.raises(ValueError, match="SHA256"):
        metadata.conditions(path, manifest["rows"])
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        metadata.conditions(path, manifest["rows"])
