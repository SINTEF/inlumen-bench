"""A run's pipeline outputs next to ServiceCraft's reference files, as one zip, for manual checks.

ServiceCraft writes the files a run's pipeline produced to
`<experiment>/evaluation/batch-NNN/output/entries/<entry>/try-NN/artifacts/`. A run scored more
than once has an entry in several batches; the latest one counts. The zip holds:

- `outputs/`: every file the pipeline wrote, as produced;
- `reference/`: the ground-truth file of each oracle check, at the same path as the output it is
  compared with, so `outputs/x.csv` and `reference/x.csv` sit side by side;
- `specified-checks.json`: each output compared on what the task specifies (see `specified`);
- `oracle-checks.json`: each check (artifact, kind, tolerances, pass or fail) and, for a failed
  one, the first difference found (columns, row count, row order, a value);
- `result.json` and `logs/`: ServiceCraft's full result and its logs for the run;
- `README.txt`: what the zip holds.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path

from .evaluate import entry_id


def _batch_number(path: Path) -> int:
    match = re.search(r"batch-(\d+)", str(path))
    return int(match.group(1)) if match else -1


def latest_try(root: Path, run_id: str) -> Path | None:
    """The `try-NN` folder of the run's latest ServiceCraft scoring, or None when never scored."""
    tries = [t for t in (root / "evaluation").glob(f"batch-*/output/entries/{entry_id(run_id)}/try-*")
             if t.is_dir()]
    return max(tries, key=lambda t: (_batch_number(t), t.name)) if tries else None


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _same(a, e, atol: float, rtol: float) -> bool:
    if isinstance(a, float) and isinstance(e, float) and math.isfinite(a) and math.isfinite(e):
        return abs(a - e) <= atol + rtol * abs(e)
    return a == e


def _csv_difference(produced: Path, reference: Path, atol: float, rtol: float) -> str:
    with produced.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns, rows = reader.fieldnames or [], list(reader)
    with reference.open(newline="") as stream:
        reader = csv.DictReader(stream)
        expected_columns, expected = reader.fieldnames or [], list(reader)
    if set(columns) != set(expected_columns):
        return (f"columns differ: missing {sorted(set(expected_columns) - set(columns))}, "
                f"extra {sorted(set(columns) - set(expected_columns))}")
    note = "column order differs; " if columns != expected_columns else ""
    if len(rows) != len(expected):
        return f"{note}{len(rows)} rows, reference has {len(expected)}"
    for i, (row, ref) in enumerate(zip(rows, expected)):
        for column in expected_columns:
            a, e = _number(row[column]), _number(ref[column])
            if not _same(a, e, atol, rtol):
                key = lambda r: json.dumps({c: r[c] for c in expected_columns}, sort_keys=True)
                if sorted(map(key, rows)) == sorted(map(key, expected)):
                    return f"{note}same rows in a different order (first at row {i})"
                return f"{note}row {i}, column {column}: {row[column]!r}, reference {ref[column]!r}"
    return note.rstrip("; ") or "no difference found"


def _json_difference(produced: Path, reference: Path, atol: float, rtol: float) -> str:
    def walk(a, e, path):
        if isinstance(e, dict):
            if not isinstance(a, dict):
                return f"{path}: {type(a).__name__}, reference object"
            if a.keys() != e.keys():
                return f"{path}: keys missing {sorted(set(e) - set(a))}, extra {sorted(set(a) - set(e))}"
            return next((d for k in e if (d := walk(a[k], e[k], f"{path}.{k}"))), None)
        if isinstance(e, list):
            if not isinstance(a, list) or len(a) != len(e):
                return f"{path}: {len(a) if isinstance(a, list) else type(a).__name__} items, reference {len(e)}"
            return next((d for i, (x, y) in enumerate(zip(a, e)) if (d := walk(x, y, f"{path}[{i}]"))), None)
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, e))
        if (numbers and not _same(float(a), float(e), atol, rtol)) or (not numbers and a != e):
            return f"{path}: {a!r}, reference {e!r}"
        return None
    return walk(json.loads(produced.read_text()), json.loads(reference.read_text()), "$") or "no difference found"


def difference(oracle: dict, produced: Path, reference: Path) -> str:
    """The first difference between an output and its reference, in words."""
    if not produced.is_file():
        return "not produced"
    atol, rtol = float(oracle.get("atol", 1e-6)), float(oracle.get("rtol", 1e-6))
    try:
        if oracle.get("kind") == "csv_equals":
            return _csv_difference(produced, reference, atol, rtol)
        if oracle.get("kind") == "json_equals":
            return _json_difference(produced, reference, atol, rtol)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        return f"could not compare: {exc}"[:200]
    return "compared by a probe, see result.json"


def _oracles(corpus_root: Path, case_id: str) -> tuple[Path, list[dict]]:
    case_dir = corpus_root / "evaluation/corpus/cases" / case_id
    spec = case_dir / "evaluation.json"
    return case_dir, (json.loads(spec.read_text()).get("oracles") or []) if spec.is_file() else []


def run_zip(root: Path, run_id: str, case_id: str, corpus_root: Path) -> bytes | None:
    """The zip of one run's outputs and their reference files; None when the run was never scored."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        if not add_run(archive, root, run_id, case_id, corpus_root):
            return None
    return buffer.getvalue()


def experiment_zip(root: Path, runs: list[tuple[str, str]], corpus_root: Path) -> tuple[bytes, int]:
    """One zip with a folder per scored run (as in `run_zip`), and the number of runs in it."""
    buffer, count = io.BytesIO(), 0
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for run_id, case_id in runs:
            count += add_run(archive, root, run_id, case_id, corpus_root, prefix=f"{run_id}/")
    return buffer.getvalue(), count


def add_run(archive: zipfile.ZipFile, root: Path, run_id: str, case_id: str, corpus_root: Path,
            prefix: str = "") -> bool:
    """Writes one run's files into `archive` under `prefix`; False when the run was never scored."""
    attempt = latest_try(root, run_id)
    if attempt is None:
        return False
    result_file = attempt / "result.json"
    result = json.loads(result_file.read_text()) if result_file.is_file() else {}
    checks = {c.get("id"): c for c in ((result.get("stages") or {}).get("oracle") or {}).get("checks") or []}
    case_dir, oracles = _oracles(corpus_root, case_id)
    artifacts = attempt / "artifacts"
    produced = sorted(p for p in artifacts.rglob("*") if p.is_file()) if artifacts.is_dir() else []
    for path in produced:
        archive.write(path, f"{prefix}outputs/{path.relative_to(artifacts).as_posix()}")
    summary = []
    for oracle in oracles:
        reference = case_dir / oracle.get("reference", "")
        if oracle.get("reference") and reference.is_file():
            archive.write(reference, f"{prefix}reference/{oracle['artifact']}")
        check = checks.get(oracle.get("id")) or {}
        status = check.get("status", "not run")
        output = artifacts / oracle.get("artifact", "")
        summary.append({
            "check": oracle.get("id"), "artifact": oracle.get("artifact"), "kind": oracle.get("kind"),
            "status": status, "produced": output.is_file(),
            **({"difference": difference(oracle, output, reference)}
               if status != "pass" and reference.is_file() else {}),
            **{k: oracle[k] for k in ("atol", "rtol", "options") if k in oracle},
        })
    archive.writestr(f"{prefix}oracle-checks.json", json.dumps(summary, indent=1) + "\n")
    try:
        from .specified import score_outputs
        from .spec import load_case
        specified = score_outputs(load_case(corpus_root, case_id), artifacts, case_dir)
        archive.writestr(f"{prefix}specified-checks.json", json.dumps(specified, indent=1) + "\n")
    except (OSError, ValueError, KeyError):
        specified = None
    if result_file.is_file():
        archive.write(result_file, f"{prefix}result.json")
    for log in sorted(attempt.glob("*.log")):
        archive.write(log, f"{prefix}logs/{log.name}")
    passed = sum(1 for s in summary if s["status"] == "pass")
    archive.writestr(f"{prefix}README.txt", (
        f"Run {run_id} (case {case_id}), scored in {attempt.relative_to(root).as_posix()}\n\n"
        f"outputs/    {len(produced)} files the pipeline wrote\n"
        "reference/  the ground-truth file of each oracle check, at the same path as its output\n"
        f"oracle-checks.json  {len(summary)} checks, {passed} passed: artifact, kind, tolerances, "
        f"status and, for a failed check, the first difference found\n"
        + (f"specified-checks.json  {specified['passed']} of {specified['compared']} outputs match on what "
           "the task specifies (required and prompt-named columns and keys; extra ones allowed)\n"
           if specified else "") +
        "result.json, logs/  ServiceCraft's full result and logs\n\n"
        "ServiceCraft's oracle compares a CSV's columns (same set and order), rows (same order) and "
        "values (numbers within the tolerances), and a JSON file's keys and values at every level.\n"))
    return True
