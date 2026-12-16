"""CPU regressions for the paired native adapter (no production data required)."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from real_pose_paired import geometry as geo
from real_pose_paired import inference as I


class Probe(torch.nn.Module):
    """Retain lag, channel, sign and scale signatures in all 20 network outputs."""

    def forward(self, x):
        return torch.cat([x[:, :, -1], -x[:, :4, 0]], dim=1)


def test_recording_local_scaled_fp32_and_physical_order():
    rng = np.random.default_rng(42)
    for scale, start in [(7.3, 0), (199.0, 7)]:
        x = rng.integers(-3000, 3000, size=(8030, 16), dtype=np.int16)
        ends, patch = geo.window_geometry(start, len(x))
        raw = I.predict_window(Probe(), x, start, ends, scale, "cpu", batch=61)
        expected = np.concatenate([x[ends], -x[ends - 255, :4]], axis=1).astype("f4") * np.float32(1 / scale)
        np.testing.assert_array_equal(raw, expected)
        assert np.all(
            ends[np.searchsorted(ends, np.asarray(I.reference_blocks(start)) * 10 + 9)]
            == np.asarray(I.reference_blocks(start)) * 10 + 9
        )
        for shifted in (10, -4, 50):
            moved = ends + shifted
            if np.all(moved % 10 == 9) and moved[0] - 255 >= start:
                observed = I.predict_window(Probe(), x, start, moved, scale, "cpu", batch=61)
                assert not np.array_equal(observed, expected)
            else:
                with pytest.raises(ValueError):
                    I.predict_window(Probe(), x, start, moved, scale, "cpu")
        with pytest.raises(ValueError, match="outside its window"):
            I.predict_window(Probe(), x[: start + 7999], start, ends, scale, "cpu")


def test_ema_warmup_and_invalid_noncentral_block_before_reduction():
    ends, patch = geo.window_geometry(7, 8020)
    raw = np.zeros((len(ends), 20), np.float32)
    alpha = np.linspace(0.89, 0.97, 20, dtype=np.float32)
    raw[0] = 1
    smooth = I.ema_window(raw, alpha)
    np.testing.assert_allclose(smooth[5], alpha**5, atol=1e-7)
    raw[:] = 1
    np.testing.assert_allclose(I.ema_window(raw, alpha), 1.0)
    valid = np.full(148, 31, dtype=np.uint8)
    first = np.flatnonzero(patch == 0)[0]
    valid[0] = 30
    raw[:] = 0
    raw[first] = 4
    use = geo.endpoint_valid(ends, patch, valid)
    smooth = I.ema_window(raw, alpha)
    avg = geo.reduce_patches(smooth, patch, use)
    np.testing.assert_allclose(avg[0], np.mean(smooth[first + 1 : first + 5], axis=0, dtype=np.float64))
    assert np.all(avg[0] > 0)  # invalid label still updates the EMA
    assert np.all(geo.reduce_patches(raw, patch, use)[0] == 0)
    assert np.all(I.ema_window(np.zeros_like(raw), alpha) == 0)  # independent window


def test_predeclared_sampling_is_identity_based():
    rows = [dict(user=str(u), start=400 * i, stem=f"stem-{u}") for u in range(15) for i in range(8)]
    a = [rows[i] for i in I.sample_indices(rows)]
    np.random.default_rng(199).shuffle(rows)
    b = [rows[i] for i in I.sample_indices(rows)]
    assert a == b and len(a) == 60 and len({r["user"] for r in a}) == 15


def test_benchmark_gate_projects_record_io_separately_and_rejects_time_memory():
    timing = dict(source_io_s=1.0, records=2, endpoint_s=3.0, output_s=0.2, rss_bytes=1000, vram_reserved_bytes=100)

    def assess():
        return I.benchmark_gate(timing, 10, 60, 120, 240, 2.0, 1000)

    g = assess()
    assert g["projected_components_s"]["source_io_s"] == 5
    assert g["projected_components_s"]["endpoint_s"] == 6
    assert g["passed"]
    timing["source_io_s"] = 1e4
    assert not assess()["passed"]
    timing.update(source_io_s=0, rss_bytes=I.MEMORY_BYTES)
    assert not assess()["passed"]
    timing.update(rss_bytes=0, vram_reserved_bytes=801)
    assert not assess()["passed"]


def native_fixture(root, scratch):
    """Use native files in a fresh interpreter, so an imported campaign package cannot shadow them."""
    import csv
    import json
    import os
    from pathlib import Path

    native = I.load_native(root)
    device = torch.device("cpu")
    native.setup_torch("benchmark")
    model_dir = os.environ.get("WEARUSFM_REALPOSE_SIGNED_MODEL_DIR")
    if model_dir:
        model_dir = Path(model_dir)
        stats, checkpoint = model_dir / "pose_stats.json", model_dir / "model_final.pt"
        assert I.digest(stats) == I.STATS_SHA and I.digest(checkpoint) == I.CHECKPOINT_SHA
    else:
        model_dir = scratch
        mu, sd = torch.arange(20) * 0.1, torch.linspace(0.1, 2.0, 20)
        (scratch / "pose_stats.json").write_text(
            json.dumps({"split": "train", "all": {"mean": mu.tolist(), "std": sd.tolist()}})
        )
        net, _, _ = native.build(0, device, 1e-4)
        checkpoint = scratch / "weights.pt"
        torch.save(native.T.denormalizer(net, mu, sd).state_dict(), checkpoint)
    candidate = I.build_model(native, checkpoint, model_dir, device, reference=False)
    reference = I.build_model(native, checkpoint, model_dir, device, reference=True)
    observations, rows, records = {}, [], {}
    for i, (user, stem, scale) in enumerate([("b", "alpha", 7.3), ("a", "zeta", 99.0)]):
        start = i * 7
        d = scratch / f"u{user}" / stem
        d.mkdir(parents=True)
        signal = np.random.default_rng(i).integers(-1000, 1000, size=(8020, 16), dtype="i2")
        np.save(d / "data_int16.npy", signal)
        (d / "metadata.json").write_text(json.dumps({"shape": list(signal.shape), "int16_scale": scale}))
        records[user, stem] = {"files": {p.name: geo.file_pin(p) for p in d.iterdir()}}
        rows.append(dict(user=user, filename=stem + ".hdf5", split="val"))
        ends, _ = geo.window_geometry(start, len(signal))
        raw = I.predict_window(candidate, signal, start, ends, scale, device)
        for j in I.reference_blocks(start):
            observations[user, stem, j] = raw[np.flatnonzero(ends == 10 * j + 9).item()]
    csv_path = scratch / "metadata.csv"
    with csv_path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))
    parity = I.keyed_parity(native, reference, records, csv_path, scratch, observations, device)
    assert parity["passed"] and len(parity["keys"]) == 6
    print("native_parity_max_abs_rad", parity["max_abs_rad"])
    bad = {key: value.copy() for key, value in observations.items()}
    first, last = list(bad)[0], list(bad)[-1]
    bad[first], bad[last] = bad[last], bad[first]
    with pytest.raises(ValueError, match="Native keyed mismatch"):
        I.keyed_parity(native, reference, records, csv_path, scratch, bad, device)
    displaced = {(u, s, j + 1): v for (u, s, j), v in observations.items()}
    with pytest.raises(ValueError, match="Native keyed mismatch"):
        I.keyed_parity(native, reference, records, csv_path, scratch, displaced, device)


def test_original_hoststore_two_recordings_and_rejected_mutations(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tarfile

    root = Path(os.environ.get("WEARUSFM_REALPOSE_NATIVE_ROOT", tmp_path / "native"))
    if not root.exists():
        if subprocess.run(["git", "cat-file", "-e", I.NATIVE_SHA], capture_output=True).returncode:
            pytest.skip("Original TEMPONet commit unavailable; set WEARUSFM_REALPOSE_NATIVE_ROOT")
        root.mkdir()
        archive = tmp_path / "native.tar"
        subprocess.run(
            [
                "git",
                "archive",
                "--output",
                str(archive),
                I.NATIVE_SHA,
                "src",
                "scripts/temponet_db8.py",
                "scripts/temponet_emg2pose.py",
            ],
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
    subprocess.run([sys.executable, __file__, str(root), str(tmp_path)], check=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    native_fixture(Path(sys.argv[1]), Path(sys.argv[2]))
