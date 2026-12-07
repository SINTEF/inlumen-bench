"""What each case specifies, read only from what a method is given.

ServiceCraft's oracle compares a run's outputs with one reference solution in exact
form: the same CSV header in the same order, the same rows in the same order, the
same JSON keys. Many reference outputs hold columns and keys the task never asks for,
so no pipeline can be expected to produce them. This module works out, per case,
which part of each reference output the task does specify:

- **columns and keys**: the artifact's `required_columns` / `required_keys` in the
  task graph, plus a reference column or JSON key the prompt names (whole word, case
  ignored; `total_customers` also matches "total customers") either in a sentence that
  names the artifact, or, for a name that is not an input column, anywhere outside the
  list of input files (a quantity the prompt defines). An input column carried into an
  output counts only where the prompt says that output holds it;
- **row order**: an output is ordered when a sentence of the prompt names it together
  with a sort phrase ("sorted by", "sort", "order by"). This is a heuristic: an order
  stated without naming the file is missed, and the rows are then compared as a set;
- **lineage**: for each reference artifact, the inputs and artifacts the reference
  computes it from (the task that writes it reads them).

The specification never looks at a method's output, so it is the same for every run.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

SPEC_VERSION = "specified@1"
_SENTENCE = re.compile(r"(?<=[.!?:])\s+(?=[A-Z0-9`*(-])|\n+")
_SORT = re.compile(r"\b(sort(?:ed|s)?|order(?:ed)?\s+by|ordering)\b", re.I)


def _mentions(text: str, name: str) -> bool:
    """`name` appears in `text` as a whole word (case ignored); underscores may be spaces."""
    for variant in {name, name.replace("_", " ")}:
        if variant and re.search(rf"(?<![\w]){re.escape(variant)}(?![\w])", text, re.I):
            return True
    return False


def _is_identifier(name: str) -> bool:
    low = name.lower()
    return low == "id" or low.endswith("_id") or low.endswith("_key")


def json_key_names(value) -> list[str]:
    """Every dict key at any level of a JSON value, in first-seen order."""
    seen: dict[str, None] = {}

    def walk(v):
        if isinstance(v, dict):
            for k, item in v.items():
                seen.setdefault(str(k))
                walk(item)
        elif isinstance(v, list):
            for item in v:
                walk(item)
    walk(value)
    return list(seen)


def ordered_by_prompt(prompt: str, artifact: str) -> str | None:
    """The prompt sentence that states a row order for `artifact`, or None."""
    stem = Path(artifact).stem
    for sentence in _SENTENCE.split(prompt):
        if not _SORT.search(sentence):
            continue
        if artifact.lower() in sentence.lower() or (len(stem) > 3 and _mentions(sentence, stem)):
            return sentence.strip()
    return None


def _without_inputs_section(prompt: str) -> str:
    """The prompt without its "Available input files" section, which lists input columns."""
    return re.sub(r"(?ims)^\s*\d+\.\s*available input files.*?(?=^\s*\d+\.\s)", "", prompt)


def _input_columns(case_dir: Path) -> set[str]:
    names: set[str] = set()
    for path in (case_dir / "inputs").glob("**/*.csv") if (case_dir / "inputs").is_dir() else []:
        with path.open(newline="") as stream:
            names.update(next(csv.reader(stream), []))
    return names


def _named(prompt: str, artifact: str, names: list[str], inputs: set[str]) -> list[str]:
    """Names the prompt gives for `artifact`: in a sentence naming it, or defined outside the inputs list."""
    body = _without_inputs_section(prompt)
    stem = Path(artifact).stem
    about = [s for s in _SENTENCE.split(body)
             if artifact.lower() in s.lower() or (len(stem) > 3 and _mentions(s, stem))]
    return [n for n in names
            if any(_mentions(s, n) for s in about) or (n not in inputs and _mentions(body, n))]


def _lineage(graph: dict) -> dict[str, list[str]]:
    """Reference artifact → what the task that writes it reads."""
    return {out: list(t.get("inputs") or []) for t in graph.get("tasks") or [] for out in t.get("outputs") or []}


def case_spec(case_dir: Path, graph: dict, prompt: str) -> dict:
    """The specification of one case.

    `case_dir` is ServiceCraft's evaluation case folder (evaluation.json and the private
    references); `graph` is the case's task_graph.json and `prompt` its prompt.txt."""
    evaluation = json.loads((case_dir / "evaluation.json").read_text())
    required = {a["path"]: a for a in evaluation.get("artifacts") or []}
    graph_required = {a.get("id"): a for a in graph.get("artifacts") or []}
    inputs = _input_columns(case_dir)
    artifacts = {}
    for oracle in evaluation.get("oracles") or []:
        name = oracle["artifact"]
        reference = case_dir / oracle["reference"]
        declared = required.get(name, {})
        declared_graph = graph_required.get(name, {})
        entry = {"kind": oracle["kind"], "reference": oracle["reference"],
                 "atol": float(oracle.get("atol", 1e-6)), "rtol": float(oracle.get("rtol", 1e-6))}
        if oracle["kind"] == "csv_equals":
            with reference.open(newline="") as stream:
                header = next(csv.reader(stream), [])
            listed = set(declared.get("required_columns") or []) | set(declared_graph.get("required_columns") or [])
            named = _named(prompt, name, [c for c in header if c not in listed], inputs)
            specified = [c for c in header if c in listed or c in named]
            evidence = ordered_by_prompt(prompt, name)
            entry.update(columns=header, specified=specified, from_required=[c for c in header if c in listed],
                         from_prompt=named, unspecified=[c for c in header if c not in specified],
                         ordered=evidence is not None, order_evidence=evidence or "")
        else:
            keys = json_key_names(json.loads(reference.read_text()))
            listed = set(declared.get("required_keys") or []) | set(declared_graph.get("required_keys") or [])
            named = _named(prompt, name, [k for k in keys if k not in listed], inputs)
            specified = [k for k in keys if k in listed or k in named]
            entry.update(keys=keys, specified=specified, from_required=[k for k in keys if k in listed],
                         from_prompt=named, unspecified=[k for k in keys if k not in specified])
        total = len(entry.get("columns") or entry.get("keys") or [])
        entry["specified_share"] = round(len(entry["specified"]) / total, 4) if total else None
        entry["thin"] = not entry["specified"] or all(_is_identifier(c) for c in entry["specified"])
        artifacts[name] = entry
    return {"version": SPEC_VERSION, "case_id": case_dir.name, "artifacts": artifacts,
            "lineage": _lineage(graph)}


def load_case(corpus_root: Path, case_id: str) -> dict:
    """The specification of `case_id` from a ServiceCraft checkout."""
    case_dir = corpus_root / "evaluation/corpus/cases" / case_id
    pipeline = corpus_root / "corpus/pipelines" / case_id
    graph = json.loads((pipeline / "task_graph.json").read_text())
    prompt_file = pipeline / "prompt.txt"
    prompt = prompt_file.read_text() if prompt_file.is_file() else (case_dir / "prompt.txt").read_text()
    return case_spec(case_dir, graph, prompt)


def all_specs(corpus_root: Path) -> dict[str, dict]:
    cases = corpus_root / "evaluation/corpus/cases"
    return {p.name: load_case(corpus_root, p.name) for p in sorted(cases.iterdir())
            if (p / "evaluation.json").is_file()}


AUDIT_COLUMNS = ("case", "artifact", "kind", "reference_columns_or_keys", "specified", "from_required",
                 "from_prompt", "unspecified", "specified_share", "thin", "ordered", "order_evidence")


def audit_rows(specs: dict[str, dict]) -> list[dict]:
    """One row per reference output: what the task specifies of it and what it doesn't."""
    rows = []
    for case_id, spec in specs.items():
        for name, a in spec["artifacts"].items():
            rows.append({
                "case": case_id, "artifact": name, "kind": "csv" if a["kind"] == "csv_equals" else "json",
                "reference_columns_or_keys": len(a.get("columns") or a.get("keys") or []),
                "specified": ";".join(a["specified"]), "from_required": ";".join(a["from_required"]),
                "from_prompt": ";".join(a["from_prompt"]), "unspecified": ";".join(a["unspecified"]),
                "specified_share": a["specified_share"], "thin": a["thin"],
                "ordered": a.get("ordered", ""), "order_evidence": a.get("order_evidence", ""),
            })
    return rows


def audit_csv(specs: dict[str, dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=AUDIT_COLUMNS)
    writer.writeheader()
    writer.writerows(audit_rows(specs))
    return buffer.getvalue()


def audit_summary(specs: dict[str, dict]) -> dict:
    rows = audit_rows(specs)
    csvs = [r for r in rows if r["kind"] == "csv"]
    jsons = [r for r in rows if r["kind"] == "json"]
    return {
        "cases": len(specs),
        "csv_outputs": len(csvs),
        "csv_with_unspecified_columns": sum(1 for r in csvs if r["unspecified"]),
        "unspecified_columns": sum(len(r["unspecified"].split(";")) for r in csvs if r["unspecified"]),
        "csv_ordered": sum(1 for r in csvs if r["ordered"]),
        "json_outputs": len(jsons),
        "json_with_unspecified_keys": sum(1 for r in jsons if r["unspecified"]),
        "thin_outputs": sum(1 for r in rows if r["thin"]),
    }
