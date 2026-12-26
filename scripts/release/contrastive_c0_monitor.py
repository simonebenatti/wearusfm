"""Advisory C0 recovery telemetry. No process control or scientific admission here."""
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Event, Thread
import time


START, END = 19618, 39237
POLL_S, SILENCE_S, HEARTBEAT_S = 10, 180, 300
TAIL_BYTES = 256 * 1024
JOIN_S = 1.0


def _tail(path, offset):
    """Sample the latest newline-terminated record, never the whole training history.

    Skip already consumed bytes, re-read an incomplete suffix. After a long gap
    only the latest record matters. The release readout separately checks every row.
    """
    with path.open("rb", buffering=0) as stream:
        end = stream.seek(0, os.SEEK_END)
        if end < offset:
            raise ValueError("metrics file shrank")
        begin = max(offset, end - TAIL_BYTES)
        stream.seek(begin)
        chunk = stream.read(end - begin)
    pos = chunk.rfind(b"\n")
    if pos < 0:
        if len(chunk) == TAIL_BYTES:
            raise ValueError("no complete metrics row in tail")
        return offset, None
    first = chunk.rfind(b"\n", 0, pos) + 1
    if first == 0 and begin != offset:
        raise ValueError("latest metrics row exceeds tail")
    row = json.loads(chunk[first:pos])
    step = row.get("step") if isinstance(row, dict) else None
    if type(step) is not int or not START <= step <= END:
        raise ValueError("invalid C0 metrics step")
    return begin + pos + 1, step


def _read(path, stop, samples):
    offset = 0
    while True:
        final = stop.is_set()
        try:
            offset, step = _tail(path, offset)
            samples.put(("sample", step))
        except (OSError, ValueError, RecursionError) as exc:
            samples.put(("error", type(exc).__name__ + ": " + str(exc)[:160]))
        if final:
            return
        stop.wait(POLL_S)


class _Progress:
    def __init__(self, budget):
        self.budget = budget
        self.step = START
        self.phase = "startup"
        self.last = self.heartbeat = 0.
        self.silent = self.late = False
        self.error = None
        self.alarms = 0

    def observe(self, elapsed, kind, value):
        events = []
        if kind == "start":
            events.append("started")
        if kind == "sample" and value is not None and value < self.step:
            kind, value = "error", "metrics step regressed"
        if kind in ("sample", "error"):
            error = value if kind == "error" else None
            if self.error != error:
                self.error = error
                events.append("read_error" if error else "read_restored")
        if kind == "sample" and value is not None and value > self.step:
            self.step, self.last = value, elapsed
            phase = "validation_save" if value == END else "train"
            if self.phase != phase:
                self.phase = phase
                events.append("phase")
            if self.silent:
                events.append("progress_restored")
                self.silent = False

        updates = self.step - START
        remaining = max(0., self.budget - elapsed)
        # Conservative cumulative rate includes torchrun startup and waits.
        rate = elapsed / updates if updates >= 500 else None
        eta = (END - self.step) * rate if rate is not None else None
        if elapsed - self.last >= SILENCE_S and not self.silent:
            self.silent = True
            self.alarms += 1
            # At END another metrics row is not expected.
            events.append("save_pending_180s" if self.step == END else "no_progress_180s")
        late = eta is not None and eta > remaining
        if late != self.late:
            self.late = late
            self.alarms += int(late)
            events.append("eta_over_budget" if late else "eta_back_in_budget")
        if elapsed - self.heartbeat >= HEARTBEAT_S:
            self.heartbeat = elapsed
            events.append("heartbeat")
        if kind == "close":
            events.append("exit")
        for event in events:
            record = {"event": event, "phase": self.phase, "elapsed_s": round(elapsed, 3),
                      "last_observed_step": self.step, "updates": updates,
                      "silence_s": round(elapsed - self.last, 3), "remaining_s": round(remaining, 3),
                      "seconds_per_update": rate, "eta_s": eta, "read_error": self.error,
                      "alarm_count": self.alarms, "advisory_only": True}
            if event == "exit":
                record.update(phase="close", previous_phase=self.phase, **value)
            yield record


def _watch(samples, outputs, start, budget):
    progress = _Progress(budget)
    kind, value = "start", None
    while True:
        for record in progress.observe(time.monotonic() - start, kind, value):
            for dest in outputs:
                dest.put(record)
        if kind == "close":
            return
        try:
            kind, value = samples.get(timeout=POLL_S)
        except Empty:
            # Even a stuck read of metrics.jsonl cannot silence the timer.
            kind, value = "tick", None


def _write(records, control):
    while True:
        row = records.get()
        line = (json.dumps(row, allow_nan=False) + "\n").encode()
        final = row["event"] == "exit"
        try:
            if control is None:
                os.write(2, b"[C0 progress] " + line)
            else:
                mode = "xb" if row["event"] == "started" else "ab"
                with (control / "progress.jsonl").open(mode) as stream:
                    stream.write(line)
                if final:
                    with (control / "progress.json").open("xb") as stream:
                        stream.write(line)
        except FileExistsError:
            return  # Do not append to a prior attempt.
        except OSError:
            pass  # The independent destination can still receive the event.
        if final:
            return


def run_monitored(command, out, control, remaining_s):
    """Run torchrun once, propagating its result. remaining_s excludes the archive reserve.

    All filesystem access, including stderr, is on daemon threads. An unavailable
    sink can lose records but cannot condition the result or delay exit indefinitely.
    """
    stop, samples = Event(), SimpleQueue()
    outputs = (SimpleQueue(), SimpleQueue())
    start = time.monotonic()
    reader = Thread(target=_read, args=(Path(out) / "metrics.jsonl", stop, samples), daemon=True)
    watch = Thread(target=_watch, args=(samples, outputs, start, remaining_s), daemon=True)
    writers = [Thread(target=_write, args=(q, dest), daemon=True)
               for q, dest in zip(outputs, (Path(control), None))]
    for thread in (*writers, watch, reader):
        thread.start()
    result = {"returncode": None, "exception": None}
    try:
        completed = subprocess.run(command, check=True)
        result["returncode"] = completed.returncode
        return completed
    except BaseException as exc:
        result.update(returncode=getattr(exc, "returncode", None), exception=type(exc).__name__)
        raise
    finally:
        stop.set()
        reader.join(timeout=JOIN_S)
        samples.put(("close", {**result, "reader_pending": reader.is_alive()}))
        for thread in (watch, *writers):
            thread.join(timeout=JOIN_S)
