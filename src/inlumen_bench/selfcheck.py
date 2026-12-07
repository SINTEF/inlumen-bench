"""Checks of the specified and functional scores themselves, on every case.

- **controls**: every reference output passes the specified level against itself, and
  every reference task graph is functionally correct against itself;
- **perturbations**: changes made on purpose to the reference outputs and graphs must
  get the expected verdict (an extra column passes, a changed specified value fails,
  an inserted validation step passes, a dropped dependency fails, ...);
- **consistency** (on scored runs, see `consistency`): a strict pass is never a
  specified or functional failure.

`run` returns every check with its verdict; any unexpected verdict stops a rescore.
"""

from __future__ import annotations

import copy
import csv
import json
import tempfile
from pathlib import Path

from .design_score import score as design_score
from .specified import compare_csv, compare_json, specified_leaves


def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _changed(value: str) -> str:
    try:
        return repr(float(value) * 1.5 + 1.0)
    except ValueError:
        return value + "_changed"


def csv_perturbations(reference: Path, entry: dict, work: Path) -> list[tuple[str, Path, str]]:
    """(name, perturbed file, expected status) for one reference CSV."""
    with reference.open(newline="") as stream:
        reader = csv.DictReader(stream)
        header, rows = list(reader.fieldnames or []), list(reader)
    out = []

    def make(name: str, h: list[str], r: list[dict], expect: str) -> None:
        path = work / f"{name}.csv"
        _write_csv(path, h, r)
        out.append((name, path, expect))

    make("identity", header, rows, "pass")
    make("extra_column", header + ["__extra"], [{**r, "__extra": "1"} for r in rows], "pass")
    if entry["unspecified"]:
        old = entry["unspecified"][0]
        make("rename_unspecified", [c if c != old else "__renamed" for c in header],
             [{("__renamed" if k == old else k): v for k, v in r.items()} for r in rows], "pass")
    spec = entry["specified"]
    key = [tuple(r.get(c) for c in spec) for r in rows]
    if spec and key != key[::-1]:
        make("rows_reversed", header, rows[::-1], "fail" if entry.get("ordered") else "pass")
    if spec:
        target = next(((i, c) for i, r in enumerate(rows) for c in spec if (r.get(c) or "").strip()), None)
        if target:
            i, column = target
            changed = [dict(r) for r in rows]
            changed[i][column] = _changed(changed[i][column])
            make("specified_value_changed", header, changed, "fail")
        dropped = spec[0]
        make("specified_column_dropped", [c for c in header if c != dropped], rows, "fail")
    return out


def json_perturbations(reference: Path, entry: dict, work: Path) -> list[tuple[str, Path, str]]:
    value = json.loads(reference.read_text())
    out = []

    def make(name: str, v, expect: str) -> None:
        path = work / f"{name}.json"
        path.write_text(json.dumps(v))
        out.append((name, path, expect))

    make("identity", value, "pass")
    if isinstance(value, dict):
        make("extra_key", {**value, "__extra": 1}, "pass")
        top = [k for k in value if k in entry["specified"]]
        if top:
            make("specified_key_dropped", {k: v for k, v in value.items() if k != top[0]}, "fail")
    leaf = next(specified_leaves(value, set(entry["specified"])), None)
    if leaf is not None and (changed_leaf := _changed_leaf(leaf[1])) is not None:
        changed = copy.deepcopy(value)
        _set_leaf(changed, leaf[0], changed_leaf)
        make("specified_value_changed", changed, "fail")
    return out


def _changed_leaf(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value * 1.5 + 1
    if isinstance(value, str):
        return value + "_changed"
    return None


def _set_leaf(value, path, new) -> None:
    for step in path[:-1]:
        value = value[step]
    value[path[-1]] = new


def output_checks(specs: dict[str, dict], corpus_root: Path) -> list[dict]:
    """Controls and perturbations of the specified output level, for every case."""
    results = []
    cases = corpus_root / "evaluation/corpus/cases"
    with tempfile.TemporaryDirectory() as tmp:
        for case_id, spec in specs.items():
            for name, entry in spec["artifacts"].items():
                reference = cases / case_id / entry["reference"]
                work = Path(tmp) / case_id / name
                work.mkdir(parents=True)
                is_csv = entry["kind"] == "csv_equals"
                variants = (csv_perturbations if is_csv else json_perturbations)(reference, entry, work)
                for perturbation, path, expect in variants:
                    got = (compare_csv if is_csv else compare_json)(path, reference, entry)["status"]
                    results.append({"part": "outputs", "case": case_id, "artifact": name,
                                    "check": perturbation, "expected": expect, "got": got})
    return results


def _task(graph: dict, task_id: str) -> dict:
    return next(t for t in graph["tasks"] if t["id"] == task_id)


def _upstream(graph: dict) -> dict[str, set[str]]:
    made = {o: t["id"] for t in graph["tasks"] for o in t.get("outputs", [])}
    direct = {t["id"]: {made[i] for i in t.get("inputs", []) if i in made} for t in graph["tasks"]}
    closed = {}
    for tid in direct:
        seen, stack = set(), list(direct[tid])
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u)
                stack.extend(direct.get(u, ()))
        closed[tid] = seen
    return closed


def design_perturbations(graph: dict) -> list[tuple[str, dict, int]]:
    """(name, perturbed graph, expected functional_correct) for one reference graph."""
    out = [("identity", copy.deepcopy(graph), 1)]
    tasks = graph["tasks"]
    made = {o: t["id"] for t in tasks for o in t.get("outputs", [])}
    up = _upstream(graph)
    readers = [(t["id"], i) for t in tasks for i in t.get("inputs", []) if i.startswith("input:")]
    if readers:
        _, item = readers[0]
        g = copy.deepcopy(graph)
        for t in g["tasks"]:
            t["inputs"] = ["__checked.csv" if i == item else i for i in t.get("inputs", [])]
        g["tasks"].insert(0, {"id": "__check_input", "inputs": [item], "outputs": ["__checked.csv"]})
        out.append(("validation_step_inserted", g, 1))
        g = copy.deepcopy(graph)
        task = _task(g, readers[0][0])
        task["inputs"] = [i for i in task["inputs"] if i != item]
        out.append(("input_dropped", g, 0))
    edges = [(made[i], t["id"], i) for t in tasks for i in t.get("inputs", []) if i in made and made[i] != t["id"]]
    if edges:
        a, b, artifact = edges[0]
        g = copy.deepcopy(graph)
        ta, tb = _task(g, a), _task(g, b)
        merged = {"id": f"{a}+{b}", "outputs": ta["outputs"] + tb["outputs"],
                  "inputs": [i for i in dict.fromkeys(ta.get("inputs", []) + tb.get("inputs", []))
                             if i not in ta["outputs"]]}
        g["tasks"] = [merged if t["id"] == a else t for t in g["tasks"] if t["id"] != b]
        g["tasks"] = [{**t, "inputs": [i for i in t.get("inputs", [])]} for t in g["tasks"]]
        out.append(("chain_merged", g, 1))
        g = copy.deepcopy(graph)
        _task(g, b)["inputs"] = [i for i in _task(g, b)["inputs"] if i != artifact]
        out.append(("dependency_dropped", g, 0))
    later = [(a, d) for d in up for a in up[d] if a != d]
    if later:
        a, d = later[0]
        g = copy.deepcopy(graph)
        _task(g, a)["inputs"] = _task(g, a).get("inputs", []) + [_task(graph, d)["outputs"][0]]
        out.append(("later_artifact_read", g, 0))
    ids = [t["id"] for t in tasks]
    independent = [(x, y) for x in ids for y in ids if x < y and x not in up[y] and y not in up[x]]
    if independent:
        x, y = independent[0]
        g = copy.deepcopy(graph)
        _task(g, y)["inputs"] = _task(g, y).get("inputs", []) + [_task(graph, x)["outputs"][0]]
        out.append(("independent_branch_joined", g, 0))
        g = copy.deepcopy(graph)
        tx, ty = _task(g, x), _task(g, y)
        merged = {"id": f"{x}+{y}", "outputs": tx["outputs"] + ty["outputs"],
                  "inputs": list(dict.fromkeys(tx.get("inputs", []) + ty.get("inputs", [])))}
        g["tasks"] = [merged if t["id"] == x else t for t in g["tasks"] if t["id"] != y]
        out.append(("independent_branches_merged", g, 0))
    return out


def design_checks(corpus_root: Path) -> list[dict]:
    """Controls and perturbations of the functional design level, for every case."""
    results = []
    for path in sorted((corpus_root / "corpus/pipelines").glob("*/task_graph.json")):
        graph = json.loads(path.read_text())
        for name, perturbed, expect in design_perturbations(graph):
            got = design_score(perturbed, graph)["functional_correct"]
            results.append({"part": "design", "case": path.parent.name, "artifact": "",
                            "check": name, "expected": "pass" if expect else "fail",
                            "got": "pass" if got else "fail"})
    return results


def run(specs: dict[str, dict], corpus_root: Path) -> list[dict]:
    return output_checks(specs, corpus_root) + design_checks(corpus_root)


def consistency(rows: list[dict]) -> list[str]:
    """Strict passes that the new levels fail, over scored runs (`results.episodes` rows)."""
    problems = []
    for row in rows:
        strict = {c.get("id"): c.get("status") for c in row.get("_oracle_checks") or []}
        for check in (row.get("specified") or {}).get("checks") or []:
            if strict.get(check["artifact"]) == "pass" and check["status"] != "pass":
                problems.append(f"{row['id']}: {check['artifact']} passes strict, fails specified "
                                f"({check.get('difference')})")
        design = row.get("design_score") or {}
        if design.get("design_correct") and design.get("binding_recall") in (1, 1.0) \
                and design.get("functional_correct") == 0:
            problems.append(f"{row['id']}: structurally identical with every binding, not functionally correct")
    return problems
