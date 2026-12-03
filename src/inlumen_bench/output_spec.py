"""The `--output-spec reference` condition: the exact shape of every output, told to the method.

ServiceCraft's oracle compares each output with a private reference file: a CSV must have the
reference's columns in the same order, a JSON file the same keys at every level. The task prompt
names the output files and, for CSVs, only the columns they must contain, so a method can meet
every stated rule and still fail the oracle. This condition takes the shapes from the reference
files (never their values) and gives them to every method in the same way:

- `prompt.txt` gets an "Exact output formats" section;
- `provided_graph.json` lists each CSV's full columns as `required_columns` and gives each JSON
  artifact a `schema` with its keys (inLUMEN's contracts declare both and check them when the
  code runs).

Results under this condition use information from the references, so they are reported apart
from the standard benchmark score.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

MODES = ("none", "reference")
# A JSON object with more keys than this, or keys that are all numbers, is keyed by data
# (one entry per cluster, team, ...): its shape is described by one example value.
MAX_NAMED_KEYS = 40
SECTION = "Exact output formats"


def reference_shapes(corpus_root: Path, case_id: str) -> dict[str, dict]:
    """{artifact path: shape} from the oracle references of one case.

    A CSV shape is {"format": "csv", "columns": [...]}; a JSON shape is
    {"format": "json", "schema": <JSON Schema of its keys and value types>}.
    """
    case_dir = corpus_root / "evaluation/corpus/cases" / case_id
    spec = json.loads((case_dir / "evaluation.json").read_text())
    shapes: dict[str, dict] = {}
    for oracle in spec.get("oracles") or []:
        reference = case_dir / oracle["reference"]
        if oracle.get("kind") == "csv_equals":
            with reference.open(newline="") as stream:
                shapes[oracle["artifact"]] = {"format": "csv", "columns": next(csv.reader(stream), [])}
        elif oracle.get("kind") == "json_equals":
            shapes[oracle["artifact"]] = {"format": "json",
                                          "schema": json_shape(json.loads(reference.read_text()))}
    return shapes


def _data_keyed(value: dict) -> bool:
    keys = list(value)
    numeric = all(k.lstrip("-").replace(".", "", 1).isdigit() for k in keys)
    return len(keys) > MAX_NAMED_KEYS or (bool(keys) and numeric)


def json_shape(value) -> dict:
    """A JSON Schema of `value`'s structure: object keys (required, no others), item shapes and
    value types. No values: numbers, strings and booleans become their type only."""
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, (int, float)):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if value is None:
        return {}
    if isinstance(value, list):
        shape: dict = {"type": "array"}
        if value:
            shape["items"] = json_shape(value[0])
        return shape
    if _data_keyed(value):
        first = next(iter(value.values()), None)
        return {"type": "object", **({"additionalProperties": json_shape(first)} if value else {})}
    return {"type": "object", "required": list(value), "additionalProperties": False,
            "properties": {key: json_shape(item) for key, item in value.items()}}


def render_shape(schema: dict, indent: str = "") -> str:
    """A short, readable outline of a JSON shape for the prompt."""
    kind = schema.get("type")
    if kind == "object" and "properties" in schema:
        lines = [f"{indent}  {key}: {render_shape(sub, indent + '  ').lstrip()}"
                 for key, sub in schema["properties"].items()]
        return "{\n" + "\n".join(lines) + f"\n{indent}}}"
    if kind == "object":
        inner = schema.get("additionalProperties")
        return f"object keyed by data values, each value {render_shape(inner, indent).lstrip()}" if inner else "object"
    if kind == "array":
        items = schema.get("items")
        return f"list of {render_shape(items, indent).lstrip()}" if items else "list"
    return kind or "null"


def prompt_section(shapes: dict[str, dict]) -> str:
    lines = [f"\n\n## {SECTION}\n",
             "Every artifact below must have exactly this shape. A CSV has exactly these columns, in this "
             "order, and no others. A JSON file has exactly these keys at every level, and no others.\n"]
    for path, shape in shapes.items():
        if shape["format"] == "csv":
            lines.append(f"- `{path}`: columns {', '.join(shape['columns'])}")
        else:
            lines.append(f"- `{path}`: {render_shape(shape['schema'])}")
    return "\n".join(lines) + "\n"


def apply(workspace: Path, shapes: dict[str, dict]) -> None:
    """Adds the shapes to the method's view of the task: the prompt and the provided graph."""
    if not shapes:
        return
    prompt = workspace / "prompt.txt"
    prompt.write_text(prompt.read_text().rstrip("\n") + prompt_section(shapes))
    graph_path = workspace / "provided_graph.json"
    if graph_path.is_file():
        graph = json.loads(graph_path.read_text())
        for artifact in graph.get("artifacts") or []:
            shape = shapes.get(artifact.get("path")) or shapes.get(artifact.get("id"))
            if not shape:
                continue
            if shape["format"] == "csv":
                artifact["required_columns"] = list(shape["columns"])
            else:
                artifact["schema"] = shape["schema"]
        graph_path.write_text(json.dumps(graph, indent=2) + "\n")
