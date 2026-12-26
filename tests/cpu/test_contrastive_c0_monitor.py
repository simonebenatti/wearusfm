"""Local monitor-only tests. No trainer, remote paths or SLURM calls."""
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import contrastive_c0_monitor as M


def line(step):
    return json.dumps({"step": step}).encode() + b"\n"


def append(path, data):
    with path.open("ab") as stream:
        stream.write(data)


def events(state, elapsed, kind="tick", value=None):
    return {r["event"]: r for r in state.observe(elapsed, kind, value)}


@pytest.fixture
def folders(tmp_path):
    out = tmp_path / "out"
    control = tmp_path / "control"
    out.mkdir()
    control.mkdir()
    (out / "metrics.jsonl").write_bytes(line(M.START))
    return out, control


def test_poll_reads_bounded_tail_and_waits_for_newline(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(M, "TAIL_BYTES", 64)
    path.write_bytes(b"not parsed\n" * 100 + line(M.START) + line(M.START + 1)[:-1])
    offset, step = M._tail(path, 0)
    assert step == M.START and offset == path.stat().st_size - len(line(M.START + 1)) + 1
    assert M._tail(path, offset) == (offset, None)
    append(path, b"\n")
    offset, step = M._tail(path, offset)
    assert step == M.START + 1
    append(path, line(M.START + 2) + line(M.START + 3))
    assert M._tail(path, offset) == (path.stat().st_size, M.START + 3)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="shrank"):
        M._tail(path, offset)


@pytest.mark.parametrize("data", [line(M.END + 1), line(M.START - 1), line(True), b"{}\n", b"?\n",
                                   b"x" * M.TAIL_BYTES, b"x" * M.TAIL_BYTES + b"\n"],
                         ids=["late", "early", "bool", "missing", "malformed", "long", "cut"])
def test_bad_row_cannot_signal_progress(tmp_path, data):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        M._tail(path, 0)


def test_separate_silence_alarms_and_recovery():
    s = M._Progress(100000)
    assert events(s, 0, "start")["started"]["phase"] == "startup"
    assert not events(s, 179.99, "sample", 19618)
    assert events(s, 180)["no_progress_180s"]["phase"] == "startup"
    assert not events(s, 200, "sample", None)
    resumed = events(s, 210, "sample", 19619)
    assert resumed["progress_restored"]["phase"] == "train"
    assert events(s, 300)["heartbeat"]["updates"] == 1
    assert "read_error" in events(s, 320, "sample", 19618)
    assert s.step == 19619
    assert "read_restored" in events(s, 330, "sample", None)
    assert "no_progress_180s" in events(s, 390)
    assert "no_progress_180s" not in events(s, 580)
    assert events(s, 590, "sample", 39237)["phase"]["phase"] == "validation_save"
    alarm = events(s, 770)
    assert "save_pending_180s" in alarm and "no_progress_180s" not in alarm
    closed = events(s, 800, "close", {"returncode": 0})["exit"]
    assert (closed["phase"], closed["previous_phase"], closed["alarm_count"]) == ("close", "validation_save", 3)


def test_500_update_wall_projection_and_recovery():
    s = M._Progress(40000)
    assert "eta_over_budget" not in events(s, 1190, "sample", 19618 + 499)
    alert = events(s, 1200, "sample", 19618 + 500)["eta_over_budget"]
    assert alert["seconds_per_update"] == 2.4
    assert alert["remaining_s"] == 38800 and alert["eta_s"] == 2.4 * (39237 - 19618 - 500)
    assert "eta_over_budget" not in events(s, 1210, "sample", 20119)
    assert "eta_back_in_budget" in events(s, 1700, "sample", 20618)
    assert "eta_over_budget" in events(s, 2200)
    assert "eta_back_in_budget" in events(s, 50000, "sample", 39237)


@pytest.mark.parametrize("code", [0, 7])
def test_original_child_status_and_final_poll(folders, capfd, code):
    out, control = folders
    path = out / "metrics.jsonl"
    step = M.END if code == 0 else M.START + 1
    cmd = [sys.executable, "-c", f"open({str(path)!r},'ab').write({line(step)!r}); raise SystemExit({code})"]
    if code:
        with pytest.raises(subprocess.CalledProcessError) as err:
            M.run_monitored(cmd, out, control, 900)
        assert err.value.cmd == cmd and err.value.returncode == code
    else:
        completed = M.run_monitored(cmd, out, control, 900)
        assert completed.args == cmd and completed.returncode == code
    assert path.read_bytes() == line(19618) + line(step)
    records = [json.loads(v) for v in (control / "progress.jsonl").read_text().splitlines()]
    assert records[0]["event"] == "started" and records[0]["phase"] == "startup"
    final = json.loads((control / "progress.json").read_text())
    assert records[-1] == final and final["event"] == "exit" and final["returncode"] == code
    assert final["last_observed_step"] == step and final["reader_pending"] is False
    assert final["previous_phase"] == ("train" if code else "validation_save")
    assert final["exception"] == ("CalledProcessError" if code else None)
    logged = [json.loads(row.split("] ", 1)[1]) for row in capfd.readouterr().err.splitlines()]
    assert records == logged


def test_child_exec_error_no_retry(folders):
    out, control = folders
    with pytest.raises(FileNotFoundError):
        M.run_monitored([str(out / "missing")], out, control, 500)
    receipt = json.loads((control / "progress.json").read_text())
    assert receipt["exception"] == "FileNotFoundError" and receipt["returncode"] is None


def test_alarms_during_unresponsive_reader_do_not_interfere(folders, monkeypatch):
    out, control = folders
    monkeypatch.setattr(M, "POLL_S", .01)
    monkeypatch.setattr(M, "SILENCE_S", .03)
    monkeypatch.setattr(M, "JOIN_S", .1)
    unlock = threading.Event()
    calls = []

    def blocked(path, offset):
        assert threading.current_thread().daemon
        unlock.wait(5)
        return offset, None

    def child(cmd, check):
        calls.append((cmd, check))
        time.sleep(.15)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(M, "_tail", blocked)
    monkeypatch.setattr(M.subprocess, "run", child)
    try:
        start = time.monotonic()
        result = M.run_monitored(["test"], out, control, 90)
        assert result.returncode == 0 and calls == [(["test"], True)]
        assert time.monotonic() - start < 2
        records = [json.loads(v) for v in (control / "progress.jsonl").read_text().splitlines()]
        assert sum(r["event"] == "no_progress_180s" for r in records) == 1
        assert records[-1]["reader_pending"] is True
    finally:
        unlock.set()


def test_stalled_control_does_not_block_stderr_or_child(folders, monkeypatch, capfd):
    out, control = folders
    unlock = threading.Event()
    real = M._write

    def writer(queue, dest):
        if dest is not None:
            unlock.wait(5)
            return
        real(queue, dest)

    monkeypatch.setattr(M, "_write", writer)
    monkeypatch.setattr(M, "JOIN_S", .1)
    try:
        start = time.monotonic()
        cp = M.run_monitored([sys.executable, "-c", "pass"], out, control, 1)
        assert cp.returncode == 0 and time.monotonic() - start < 2
        assert '"event": "exit"' in capfd.readouterr().err
    finally:
        unlock.set()


def test_unreadable_metrics_and_no_clobber(folders, capfd):
    out, control = folders
    (out / "metrics.jsonl").write_bytes(b"malformed\n")
    prior = control / "progress.jsonl"
    prior.write_text("original")
    M.run_monitored([sys.executable, "-c", "pass"], out, control, 1)
    assert prior.read_text() == "original"
    err = capfd.readouterr().err
    assert '"event": "read_error"' in err and '"event": "exit"' in err
