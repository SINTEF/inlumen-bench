"""Outputs compared with the reference on what the task specifies (see `spec`).

Next to ServiceCraft's strict oracle, which stays the official score:

- **specified**: every specified CSV column / JSON key is present and its values match
  the reference within the case's tolerances (ServiceCraft's own number rule). Extra
  columns and keys are allowed. CSV rows are compared in order when the prompt states
  an order, otherwise as a multiset;
- **diagnostic** (reported, never counted): for each unspecified reference column, an
  output column holding the same values under another name.

Values are compared as ServiceCraft reads them: a CSV cell that parses as a number is a
number, anything else a string. Two missing values (empty or NaN) are equal here.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .spec import SPEC_VERSION

MAX_ROWS = 2_000_000


def _cell(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return None if math.isnan(number) else number


def _same(actual, expected, atol: float, rtol: float) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual == expected and type(actual) is type(expected)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        a, e = float(actual), float(expected)
        if math.isnan(a) and math.isnan(e):
            return True
        return math.isfinite(a) and math.isfinite(e) and abs(a - e) <= atol + rtol * abs(e)
    if expected in ("", None) and actual in ("", None):
        return True
    return actual == expected


def _sort_key(row: tuple):
    return tuple((0, round(v, 4)) if isinstance(v, float) else (1, "" if v is None else str(v)) for v in row)


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = []
        for i, row in enumerate(reader):
            if i >= MAX_ROWS:
                raise ValueError("too many rows")
            rows.append(row)
        return list(reader.fieldnames or []), rows


def compare_csv(produced: Path, reference: Path, entry: dict) -> dict:
    """One CSV output on its specified columns: status pass/fail and the first difference."""
    atol, rtol, columns = entry["atol"], entry["rtol"], entry["specified"]
    header, rows = _read_csv(produced)
    ref_header, ref_rows = _read_csv(reference)
    result = {"specified_columns": len(columns), "ordered": entry.get("ordered", False)}
    missing = [c for c in columns if c not in header]
    if missing:
        return {**result, "status": "fail", "difference": f"missing specified columns {missing}"}
    if len(rows) != len(ref_rows):
        return {**result, "status": "fail", "difference": f"{len(rows)} rows, reference has {len(ref_rows)}"}
    got = [tuple(_cell(r.get(c)) for c in columns) for r in rows]
    want = [tuple(_cell(r.get(c)) for c in columns) for r in ref_rows]
    in_order = all(_same(a, e, atol, rtol) for ga, we in zip(got, want) for a, e in zip(ga, we))
    result["row_order_matches"] = in_order
    if in_order:
        return {**result, "status": "pass"}
    if not entry.get("ordered"):
        sorted_got, sorted_want = sorted(got, key=_sort_key), sorted(want, key=_sort_key)
        if all(_same(a, e, atol, rtol) for ga, we in zip(sorted_got, sorted_want) for a, e in zip(ga, we)):
            return {**result, "status": "pass"}
        got, want = sorted_got, sorted_want
    for i, (ga, we) in enumerate(zip(got, want)):
        for column, a, e in zip(columns, ga, we):
            if not _same(a, e, atol, rtol):
                where = f"row {i}" if entry.get("ordered") else f"sorted row {i}"
                return {**result, "status": "fail", "difference": f"{where}, column {column}: {a!r}, reference {e!r}"}
    return {**result, "status": "fail", "difference": "rows differ"}


def renamed_columns(produced: Path, reference: Path, entry: dict) -> dict[str, str]:
    """Diagnostic: unspecified reference column → output column with the same values in the same rows."""
    try:
        header, rows = _read_csv(produced)
        _, ref_rows = _read_csv(reference)
    except (OSError, ValueError, csv.Error):
        return {}
    if len(rows) != len(ref_rows) or not rows:
        return {}
    # Align the rows on the specified columns, so a different row order doesn't hide a column.
    if entry["specified"]:
        def by_specified(row):
            return _sort_key(tuple(_cell(row.get(c)) for c in entry["specified"]))
        rows, ref_rows = sorted(rows, key=by_specified), sorted(ref_rows, key=by_specified)
    found = {}
    candidates = [c for c in header if c not in entry["specified"]]
    for column in entry["unspecified"]:
        if column in header:
            want = [_cell(r.get(column)) for r in ref_rows]
            if all(_same(_cell(r.get(column)), e, entry["atol"], entry["rtol"]) for r, e in zip(rows, want)):
                found[column] = column
            continue
        want = [_cell(r.get(column)) for r in ref_rows]
        for other in candidates:
            if other in found.values():
                continue
            if all(_same(_cell(r.get(other)), e, entry["atol"], entry["rtol"]) for r, e in zip(rows, want)):
                found[column] = other
                break
    return found


def _has_specified(value, keys: set[str]) -> bool:
    if isinstance(value, dict):
        return any(k in keys or _has_specified(v, keys) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_specified(v, keys) for v in value)
    return False


def specified_leaves(value, keys: set[str], path=(), under=False):
    """(path, leaf) for every leaf whose nearest dict key is specified."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from specified_leaves(v, keys, path + (k,), k in keys)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from specified_leaves(v, keys, path + (i,), under)
    elif under:
        yield path, value


def _json_difference(actual, expected, keys: set[str], atol: float, rtol: float, path: str = "$",
                     under: bool = False) -> tuple[str | None, int]:
    """First difference on the specified part, and how many values were compared.

    A key is required when it is specified or holds a specified key; a leaf is compared
    when its nearest key is specified; a list is compared item by item (same length)
    when it sits under a specified key or holds one."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return f"{path}: {type(actual).__name__}, reference object", 0
        compared = 0
        for k, v in expected.items():
            specified = k in keys
            if not (specified or _has_specified(v, keys)):
                continue
            if k not in actual:
                return f"{path}.{k}: missing", compared
            diff, n = _json_difference(actual[k], v, keys, atol, rtol, f"{path}.{k}", specified)
            compared += n
            if diff:
                return diff, compared
        return None, compared
    if isinstance(expected, list):
        if not (under or _has_specified(expected, keys)):
            return None, 0
        if not isinstance(actual, list) or len(actual) != len(expected):
            size = len(actual) if isinstance(actual, list) else type(actual).__name__
            return f"{path}: {size} items, reference {len(expected)}", 0
        compared = 0
        for i, (a, e) in enumerate(zip(actual, expected)):
            diff, n = _json_difference(a, e, keys, atol, rtol, f"{path}[{i}]", under)
            compared += n
            if diff:
                return diff, compared
        return None, compared
    if not under:
        return None, 0
    if not _same(actual, expected, atol, rtol):
        return f"{path}: {actual!r}, reference {expected!r}", 1
    return None, 1


def compare_json(produced: Path, reference: Path, entry: dict) -> dict:
    """One JSON output on its specified keys (see `_json_difference`); extra keys are allowed."""
    keys = set(entry["specified"])
    diff, compared = _json_difference(json.loads(produced.read_text()), json.loads(reference.read_text()),
                                      keys, entry["atol"], entry["rtol"])
    result = {"specified_keys": len(keys), "compared_values": compared}
    return {**result, "status": "fail", "difference": diff} if diff else {**result, "status": "pass"}


def score_outputs(spec: dict, artifacts: Path, case_dir: Path) -> dict:
    """Every oracle output of a run at the specified level, with diagnostics."""
    checks = []
    for name, entry in spec["artifacts"].items():
        produced, reference = artifacts / name, case_dir / entry["reference"]
        check = {"artifact": name, "kind": "csv" if entry["kind"] == "csv_equals" else "json",
                 "thin": entry["thin"]}
        if not produced.is_file():
            checks.append({**check, "status": "fail", "difference": "not produced"})
            continue
        try:
            if entry["kind"] == "csv_equals":
                outcome = compare_csv(produced, reference, entry)
                if entry["unspecified"]:
                    outcome["renamed_matches"] = renamed_columns(produced, reference, entry)
            else:
                outcome = compare_json(produced, reference, entry)
        except (OSError, ValueError, csv.Error, UnicodeDecodeError) as exc:
            outcome = {"status": "fail", "difference": f"could not compare: {exc}"[:200]}
        checks.append({**check, **outcome})
    passed = sum(1 for c in checks if c["status"] == "pass")
    unspecified = sum(len(e["unspecified"]) for e in spec["artifacts"].values() if e["kind"] == "csv_equals")
    renamed = sum(len(c.get("renamed_matches") or {}) for c in checks)
    return {"method": SPEC_VERSION, "checks": checks, "compared": len(checks), "passed": passed,
            "all_pass": int(passed == len(checks)) if checks else None,
            "unspecified_columns": unspecified, "unspecified_columns_matched": renamed}


PRE_ORACLE_STAGES = ("submission", "static", "definition_graph", "execution", "contracts")
_SPECS: dict[tuple[str, str], dict] = {}


def for_run(root: Path, run_id: str, case_id: str, corpus_root: Path, stages: dict | None) -> dict | None:
    """The specified-level result of a scored run, from its latest ServiceCraft try; None if never scored.

    `complete` mirrors ServiceCraft's complete success with the oracle at the specified level:
    every stage up to and including contracts passed, and every specified check passed."""
    from .outputs import latest_try
    from .spec import load_case

    attempt = latest_try(root, run_id)
    if attempt is None:
        return None
    key = (str(corpus_root), case_id)
    if key not in _SPECS:
        _SPECS[key] = load_case(corpus_root, case_id)
    result = score_outputs(_SPECS[key], attempt / "artifacts", corpus_root / "evaluation/corpus/cases" / case_id)
    before_oracle = all((stages or {}).get(s) == "pass" for s in PRE_ORACLE_STAGES)
    result["complete"] = int(before_oracle and result["all_pass"] == 1)
    return result
