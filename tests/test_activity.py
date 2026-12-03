import json
import threading
import time

import pytest

from inlumen_bench import activity, evaluate, jobs


@pytest.fixture(autouse=True)
def fast_heartbeat(monkeypatch):
    monkeypatch.setattr(activity, "HEARTBEAT_S", 0.05)


def test_a_second_claim_is_refused_while_the_first_is_alive(tmp_path):
    with activity.claim(tmp_path, "run x") as held:
        held.update(phase="scoring", scoring={"batch": "batch-001", "done": 3, "total": 20})
        live = activity.current(tmp_path)
        assert live["phase"] == "scoring" and live["scoring"]["done"] == 3
        with pytest.raises(activity.ExperimentBusy, match="bench run x"):
            with activity.claim(tmp_path, "evaluate x"):
                pass
    # Released on exit: nothing holds the experiment, and a new claim works.
    assert activity.current(tmp_path) is None and not (tmp_path / activity.ACTIVITY_FILE).exists()
    with activity.claim(tmp_path, "evaluate x"):
        assert activity.current(tmp_path)["command"] == "evaluate x"


def test_a_stale_claim_counts_as_gone(tmp_path):
    old = time.time() - activity.STALE_S - 1
    (tmp_path / activity.ACTIVITY_FILE).write_text(json.dumps(
        {"token": "dead", "command": "run x", "heartbeat": old, "started": old}))
    assert activity.current(tmp_path) is None
    with activity.claim(tmp_path, "run x") as held:
        assert held.data["token"] != "dead"


def test_the_heartbeat_keeps_the_claim_fresh_and_carries_a_stop_request(tmp_path):
    stopped = threading.Event()
    with activity.claim(tmp_path, "run x", on_stop=stopped.set):
        first = activity.current(tmp_path)["heartbeat"]
        time.sleep(0.2)
        assert activity.current(tmp_path)["heartbeat"] > first
        assert activity.request_stop(tmp_path)
        assert stopped.wait(2)
    assert not activity.request_stop(tmp_path)  # nothing left to stop


def test_kill_run_releases_the_claim_of_a_killed_process(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "kill_containers", lambda experiment: 0)
    (tmp_path / "episodes").mkdir()
    now = time.time()
    (tmp_path / activity.ACTIVITY_FILE).write_text(json.dumps({"token": "t", "heartbeat": now, "started": now}))
    jobs.kill_run(None, tmp_path, log=lambda m: None)
    assert activity.current(tmp_path) is None


def test_scoring_progress_is_reported_as_servicecraft_writes_its_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "POLL_S", 0.01)
    output = tmp_path / "output"
    output.mkdir()

    class Proc:
        """Finishes after ServiceCraft has written two progress steps."""
        returncode = 0
        steps = iter([1, 2])

        def poll(self):
            try:
                (output / "summary.json").write_text(json.dumps({"processed": next(self.steps)}))
                return None
            except StopIteration:
                return 0

    seen = []
    evaluate._follow(Proc(), output, 2, log=lambda m: None, progress=seen.append)
    assert seen == [1, 2]


def test_batches_run_side_by_side_and_progress_adds_up(tmp_path, monkeypatch):
    """Scoring runs several ServiceCraft batches at once and reports the entries done in all."""
    import sys

    monkeypatch.setattr(evaluate, "POLL_S", 0.02)
    script = tmp_path / "fake_servicecraft.py"
    script.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--output') + 1]); out.mkdir(parents=True)\n"
        "(out.parent / 'started').write_text(str(time.time()))\n"
        "time.sleep(0.3)\n"
        "(out / 'summary.json').write_text(json.dumps({'processed': 2}))\n")

    class Corpus:
        def evaluator_command(self, *args):
            return [sys.executable, str(script), *args], None, str(tmp_path)

    batches = []
    for n in range(4):
        batch = tmp_path / f"batch-{n:03d}"
        batch.mkdir()
        batches.append(batch)
    seen = []
    start = time.time()
    evaluate._run_batches(Corpus(), batches, 4, 8, log=lambda m: None, progress=seen.append)
    assert time.time() - start < 1.0  # four 0.3 s batches, not one after the other
    assert seen[-1] == 8
    assert all((b / "output" / "summary.json").is_file() for b in batches)
