"""What is running on an experiment right now, wherever it was started.

Every `bench run` and `bench evaluate` claims its experiment with `<experiment>/.activity.json`
while it works: the command, where it runs, the phase (generating or scoring), ServiceCraft's
scoring progress, and a heartbeat refreshed every few seconds. The dashboard reads the file, so
it knows an experiment is busy even when the work was started from the command line (in another
container), shows the scoring progress, and doesn't offer to start a second run or scoring of the
same experiment. A second claim on the same experiment is refused while the file is fresh.

Stop works through the same file: the dashboard sets `stop_requested`, and the process that holds
the claim stops itself (its containers, its runs) at its next heartbeat. A claim whose heartbeat
is older than `STALE_S` (a killed process) counts as gone.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

ACTIVITY_FILE = ".activity.json"
HEARTBEAT_S = 3.0
STALE_S = 30.0


class ExperimentBusy(Exception):
    """Another process is working on the experiment."""


def _path(root: Path) -> Path:
    return root / ACTIVITY_FILE


def _load(root: Path) -> dict | None:
    try:
        return json.loads(_path(root).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _write(root: Path, data: dict) -> None:
    tmp = root / f"{ACTIVITY_FILE}.{data['token']}.tmp"
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(_path(root))


def is_fresh(data: dict | None, now: float | None = None) -> bool:
    return bool(data) and (now or time.time()) - float(data.get("heartbeat") or 0) < STALE_S


def current(root: Path) -> dict | None:
    """The live claim on the experiment, or None when nothing works on it."""
    data = _load(root)
    return data if is_fresh(data) else None


def describe(data: dict) -> str:
    since = time.strftime("%H:%M:%S", time.localtime(data.get("started") or 0))
    return f"`bench {data.get('command', '?')}` on {data.get('host', '?')} since {since}"


def request_stop(root: Path) -> bool:
    """Asks the process holding the claim to stop. False when nothing holds it."""
    data = current(root)
    if not data:
        return False
    data["stop_requested"] = time.time()
    _write(root, data)
    return True


class Claim:
    def __init__(self, root: Path, data: dict) -> None:
        self.root = root
        self.data = data
        self.lock = threading.Lock()

    def update(self, **fields) -> None:
        """Changes fields such as `phase` or `scoring` and writes them at once."""
        with self.lock:
            self.data.update(fields)
            self.data["heartbeat"] = time.time()
            self._save()

    def _save(self) -> None:
        on_disk = _load(self.root)
        if on_disk and on_disk.get("token") == self.data["token"] and on_disk.get("stop_requested"):
            self.data["stop_requested"] = on_disk["stop_requested"]
        _write(self.root, self.data)

    def beat(self) -> bool:
        """Refreshes the heartbeat; True when a stop was requested."""
        with self.lock:
            self.data["heartbeat"] = time.time()
            self._save()
            return bool(self.data.get("stop_requested"))


@contextmanager
def claim(root: Path, command: str, on_stop: Callable[[], None] | None = None):
    """Holds the experiment for this process; raises ExperimentBusy when another holds it.

    `on_stop` runs in the heartbeat thread when the dashboard asks for a stop."""
    root.mkdir(parents=True, exist_ok=True)
    existing = _load(root)
    if is_fresh(existing):
        raise ExperimentBusy(f"{root.name} is busy: {describe(existing)}"
                             f" ({existing.get('phase', 'working')}). Stop it first, or wait until it ends.")
    now = time.time()
    data = {"token": uuid.uuid4().hex, "command": command, "host": socket.gethostname(), "pid": os.getpid(),
            "started": now, "heartbeat": now, "phase": "starting", "scoring": None, "stop_requested": None}
    _write(root, data)
    # Two processes starting at the same moment: the last write wins, the other one backs off.
    time.sleep(0.05)
    if (_load(root) or {}).get("token") != data["token"]:
        raise ExperimentBusy(f"{root.name} was claimed by another process at the same moment")
    held = Claim(root, data)
    done = threading.Event()

    def heartbeat() -> None:
        while not done.wait(HEARTBEAT_S):
            try:
                stop = held.beat()
            except OSError:
                continue
            if stop and on_stop is not None:
                on_stop()
                return

    thread = threading.Thread(target=heartbeat, daemon=True, name="activity-heartbeat")
    thread.start()
    try:
        yield held
    finally:
        done.set()
        thread.join(timeout=HEARTBEAT_S + 1)
        if (_load(root) or {}).get("token") == data["token"]:
            try:
                _path(root).unlink()
            except OSError:
                pass
