"""Scoring through ServiceCraft's own batch evaluator, run as a separate command.

Each call evaluates the generated episodes that have no evaluation yet, in a new
`evaluation/batch-NNN/` folder (ServiceCraft's resume rejects changed manifests).
Controls come from the locally requalified corpus, so their images exist here.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from .corpus import Corpus, CorpusError, ensure_images
from .events import EventLog
from .metrics import execution_summary, static_summary
from .runner import Experiment, _write_state, episode_state, record_usage

POLL_S = 2.0
SCORE_WORKERS = 4  # Each ServiceCraft container may use 1 GB and one CPU.


def entry_id(episode_id: str) -> str:
    """ServiceCraft accepts only [A-Za-z0-9_-] in entry IDs; model names often have dots."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", episode_id)


def evaluate_experiment(root: Path, corpus: Corpus, log=print, activity=None,
                        workers: int = SCORE_WORKERS) -> Path | None:
    """Scores the generated episodes; returns the last batch folder.

    `activity` (an activity.Claim) receives the phase and ServiceCraft's progress, for the
    dashboard. `workers`: how many ServiceCraft batches (one per case) run at the same time."""
    exp = Experiment.load(root)
    ensure_images(corpus, log)
    registry = corpus.registry(qualified=True)
    cases = {c["case_id"]: c for c in registry["cases"]}
    qroot = corpus.qualified_corpus

    entries, controls, waiting, by_entry = [], {}, [], {}
    for ep in exp.episodes():
        ep_dir = root / "episodes" / ep["id"]
        state = episode_state(ep_dir)
        if not state or state.get("status") != "generated":
            continue
        case = cases.get(ep["case_id"])
        if not case:
            raise CorpusError(f"{ep['case_id']} is not in the qualified corpus")
        control_id = f"control_{ep['case_id'][:3]}"
        case_dir = qroot / "cases" / ep["case_id"]
        controls[control_id] = {
            "profile": case["dependency_profile"],
            "candidate": str(qroot / case["control"]) if not Path(case["control"]).is_absolute() else case["control"],
            "inputs": str(case_dir / "inputs"),
            "spec": str(qroot / case["evaluation_spec"]),
        }
        eid = entry_id(ep["id"])
        if eid in by_entry:
            raise CorpusError(f"episodes {by_entry[eid]} and {ep['id']} map to the same evaluator ID {eid}")
        by_entry[eid] = ep["id"]
        entries.append({
            "id": eid,
            "control": control_id,
            "candidate": str(ep_dir / "submission"),
            "inputs": str(case_dir / "inputs"),
            "spec": str(qroot / case["evaluation_spec"]),
            "metadata": {
                "method": ep["method"],
                "model": ep["model"],
                "track": ep["track"],
                "repetition": ep["repetition"],
                "attempt": 0,
                "episode_id": ep["id"],
                "checkpoint_sha256": (state.get("checkpoints") or [{}])[-1].get("sha256"),
            },
        })
        waiting.append(ep_dir)
    if not entries:
        log("nothing to evaluate")
        return None

    batches = root / "evaluation"
    batches.mkdir(exist_ok=True)
    # One batch per case, several at a time: ServiceCraft scores a batch one entry after
    # the other, and each case needs its control once anyway. workers=1: one batch, as before.
    if workers <= 1:
        groups = [entries]
    else:
        by_case: dict[str, list] = {}
        for entry in entries:
            by_case.setdefault(entry["control"], []).append(entry)
        groups = list(by_case.values())
    first = len(list(batches.glob("batch-*"))) + 1
    jobs = []
    for offset, group in enumerate(groups):
        batch = batches / f"batch-{first + offset:03d}"
        batch.mkdir()
        used = {e["control"] for e in group}
        group_controls = {k: v for k, v in controls.items() if k in used}
        profiles = {name: prof for name, prof in registry["profiles"].items()
                    if name in {c["profile"] for c in group_controls.values()}}
        manifest = {
            "schema_version": "servicecraft.experiment@1",
            "profiles": profiles,
            "controls": group_controls,
            "entries": group,
            "infrastructure_retries": 1,
        }
        (batch / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        jobs.append((batch, group))

    events = {Path(d).name: EventLog(Path(d) / "events.jsonl", Path(d).name) for d in waiting}
    for ev in events.values():
        ev.emit("phase_started", phase="evaluate")
    label = jobs[0][0].name if len(jobs) == 1 else f"{jobs[0][0].name}–{jobs[-1][0].name[6:]}"
    log(f"evaluating {len(entries)} submissions with {len(controls)} controls in {len(jobs)} "
        f"batch{'es' if len(jobs) > 1 else ''}, {min(workers, len(jobs)) or 1} at a time → {batches}/{label}")
    progress = (lambda done: activity.update(phase="scoring", scoring={
        "batch": label, "done": done, "total": len(entries), "runs": [Path(d).name for d in waiting]})
    ) if activity is not None else (lambda done: None)
    progress(0)
    _run_batches(corpus, [batch for batch, _ in jobs], max(1, workers), len(entries), log, progress)

    for batch, group in jobs:
        _record(batch, {by_entry[e["id"]] for e in group}, waiting, by_entry, events, root, corpus.root)
    return jobs[-1][0]


def _run_batches(corpus: Corpus, batches: list[Path], workers: int, total: int, log, progress) -> None:
    """Runs ServiceCraft on each batch, `workers` at a time, and reports the entries scored so far."""
    queue, running, finished, last = list(batches), {}, [], -1
    try:
        while queue or running:
            while queue and len(running) < workers:
                batch = queue.pop(0)
                cmd, env, cwd = corpus.evaluator_command("batch", str(batch / "manifest.json"),
                                                         "--output", str(batch / "output"))
                out = (batch / "batch.log").open("w")
                running[batch] = (subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT), out)
            time.sleep(POLL_S)
            for batch, (proc, out) in list(running.items()):
                if proc.poll() is not None:
                    out.close()
                    del running[batch]
                    finished.append(batch)
                    if proc.returncode == 2 and not (batch / "output/results.jsonl").is_file():
                        raise CorpusError(f"batch setup failed; see {batch / 'batch.log'}")
            done = sum(_processed(b / "output") for b in [*finished, *running])
            if done != last:
                last = done
                log(f"evaluated {done}/{total}")
                progress(done)
    finally:
        for proc, out in running.values():
            proc.kill()
            out.close()
    log(f"evaluated {sum(_processed(b / 'output') for b in batches)}/{total}")


def _record(batch: Path, episode_ids: set[str], waiting: list[Path], by_entry: dict, events: dict,
            root: Path | None = None, corpus_root: Path | None = None) -> None:
    """Writes one batch's ServiceCraft results into its episodes."""
    rows = {}
    results = batch / "output/results.jsonl"
    if results.is_file():
        for line in results.read_text().splitlines():
            row = json.loads(line)
            eid = row.get("id") or row.get("entry_id")
            rows[by_entry.get(eid, eid)] = row
    for ep_dir in waiting:
        if ep_dir.name not in episode_ids:
            continue
        state = episode_state(ep_dir)
        row = rows.get(ep_dir.name)
        if row is None:
            continue
        (ep_dir / "evaluation.json").write_text(json.dumps(row, indent=2) + "\n")
        # Blocked or infrastructure results stay "generated" so the next call retries them.
        report = batch / "output" / row["report"] if row.get("report") else None
        state.update(evaluation_batch=batch.name, scores=row.get("scores"),
                     stages=row.get("stages"), evaluation_status=row.get("status"),
                     evaluation_report=str(report) if report else None)
        if report is not None and (report / "result.json").is_file():
            # RQ2: did Dagster load and complete the pipeline, what it produced.
            result = json.loads((report / "result.json").read_text())
            state["execution"] = execution_summary(result, report)
            state["static"] = static_summary(result)
        if root is not None and corpus_root is not None and row.get("stages"):
            from .specified import for_run
            try:  # the strict score stays the official one; never let this block recording it
                outcome = for_run(root, ep_dir.name, state["case_id"], corpus_root, row.get("stages"))
            except Exception as exc:  # noqa: BLE001
                outcome = {"error": str(exc)[:300]}
            if outcome is not None:
                state["specified"] = outcome
        if row.get("status") == "evaluated":
            state["status"] = "evaluated"
        events[ep_dir.name].emit("phase_finished", phase="evaluate", scores=row.get("scores"))
        record_usage(ep_dir, state)
        _write_state(ep_dir, state)


def _follow(proc: subprocess.Popen, output: Path, total: int, log, progress=lambda done: None) -> None:
    """Reports progress from ServiceCraft's incremental summary.json."""
    last = -1
    while proc.poll() is None:
        time.sleep(POLL_S)
        done = _processed(output)
        if done != last:
            last = done
            log(f"evaluated {done}/{total}")
            progress(done)
    log(f"evaluated {_processed(output)}/{total} (exit {proc.returncode})")


def _processed(output: Path) -> int:
    summary = output / "summary.json"
    try:
        data = json.loads(summary.read_text())
    except (OSError, json.JSONDecodeError):
        return 0
    for key in ("processed", "completed", "entries_processed"):
        if isinstance(data.get(key), int):
            return data[key]
    if isinstance(data.get("entries"), list):
        return len(data["entries"])
    return 0
