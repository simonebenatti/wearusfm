"""Advisory C0 recovery and continuation telemetry. No process control or scientific admission here."""
from functools import partial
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


def _bounds(cell):
    if cell is None or cell in ("CN-39237", "CR-39237"):
        return START, END
    if cell in ("C0-49046", "CN-49046", "CR-49046"):
        return END, 49046
    raise ValueError("not a remaining contrastive segment")


def _tail(path, offset, *, cell=None):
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
    lower, upper = _bounds(cell)
    if type(step) is not int or not lower <= step <= upper:
        raise ValueError(f"invalid {cell or 'C0'} metrics step")
    return begin + pos + 1, step


def _read(path, stop, samples, tail):
    offset = 0
    while True:
        final = stop.is_set()
        try:
            offset, step = tail(path, offset)
            samples.put(("sample", step))
        except (OSError, ValueError, RecursionError) as exc:
            samples.put(("error", type(exc).__name__ + ": " + str(exc)[:160]))
        if final:
            return
        stop.wait(POLL_S)


class _Progress:
    def __init__(self, budget, *, cell=None):
        self.budget = budget
        self.cell = cell
        self.lower, self.upper = _bounds(cell)
        self.step = self.lower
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
            phase = "validation_save" if value == self.upper else "train"
            if self.phase != phase:
                self.phase = phase
                events.append("phase")
            if self.silent:
                events.append("progress_restored")
                self.silent = False

        updates = self.step - self.lower
        remaining = max(0., self.budget - elapsed)
        # Conservative cumulative rate includes torchrun startup and waits.
        rate = elapsed / updates if updates >= 500 else None
        eta = (self.upper - self.step) * rate if rate is not None else None
        if elapsed - self.last >= SILENCE_S and not self.silent:
            self.silent = True
            self.alarms += 1
            # At the endpoint another metrics row is not expected.
            events.append("save_pending_180s" if self.step == self.upper else "no_progress_180s")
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
            if self.cell is not None:
                record["cell"] = self.cell
            if event == "exit":
                record.update(phase="close", previous_phase=self.phase, **value)
            yield record


def _watch(samples, outputs, start, progress):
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
                os.write(2, f"[{row.get('cell', 'C0')} progress] ".encode() + line)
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


def run_monitored(command, out, control, remaining_s, *, cell=None):
    """Run torchrun once, propagating its result. remaining_s excludes the archive reserve.

    All filesystem access, including stderr, is on daemon threads. An unavailable
    sink can lose records but cannot condition the result or delay exit indefinitely.
    """
    # Validate the cell before starting any daemon or executing the child.
    # With cell=None preserve the original 19,618 -> 39,237 C0 recovery log format.
    progress = _Progress(remaining_s, cell=cell)
    tail = _tail if cell is None else partial(_tail, cell=cell)
    stop, samples = Event(), SimpleQueue()
    outputs = (SimpleQueue(), SimpleQueue())
    start = time.monotonic()
    reader = Thread(target=_read, args=(Path(out) / "metrics.jsonl", stop, samples, tail), daemon=True)
    watch = Thread(target=_watch, args=(samples, outputs, start, progress), daemon=True)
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
