"""`bench rescore`: the specified and functional scores for every experiment, in one step.

1. Work out what each case specifies (`spec`) and write it to the exports folder, with
   the benchmark audit table;
2. check the scores themselves on every case (`selfcheck`): controls and perturbations.
   Any unexpected verdict stops here, before a run is touched;
3. recompute every run's measures (which adds the specified and functional scores);
4. check consistency on the scored runs: a strict pass is never a new-level failure;
5. write the sample for hand labelling.

No model calls; the strict ServiceCraft scores are not changed.
"""

from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path

from . import selfcheck, spec
from .corpus import Corpus
from .outputs import latest_try
from .results import episodes
from .runner import Experiment, recompute

SAMPLE_SEED = 20261207


def _csv(rows: list[dict], columns: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_specs(corpus: Corpus, exports: Path) -> dict[str, dict]:
    specs = spec.all_specs(corpus.root)
    folder = exports / "specification"
    folder.mkdir(parents=True, exist_ok=True)
    for case_id, case in specs.items():
        (folder / f"{case_id}.json").write_text(json.dumps(case, indent=1) + "\n")
    (exports / "spec-audit.csv").write_text(spec.audit_csv(specs))
    return specs


def strict_checks(root: Path, run_id: str) -> list[dict]:
    attempt = latest_try(root, run_id)
    result_file = attempt / "result.json" if attempt else None
    if result_file is None or not result_file.is_file():
        return []
    result = json.loads(result_file.read_text())
    return [c for c in ((result.get("stages") or {}).get("oracle") or {}).get("checks") or [] if "id" in c]


def consistency(roots: list[Path]) -> list[str]:
    rows = []
    for root in roots:
        for row in episodes(root):
            if row.get("specified"):
                row["_oracle_checks"] = strict_checks(root, row["id"])
            rows.append(row)
    return selfcheck.consistency(rows)


def validation_sample(roots: list[Path], size: int = 30, seed: int = SAMPLE_SEED) -> list[dict]:
    """`size` designs and `size` output checks for hand labelling, half of each drawn from
    the items where the strict and the new score disagree."""
    designs, outputs = [], []
    for root in roots:
        stage = Experiment.load(root).stage
        for row in episodes(root):
            base = {"experiment": root.name, "run": row["id"], "case": row["case_id"],
                    "condition": row.get("condition") or "", "method": row.get("method") or ""}
            d = row.get("design_score") or {}
            if stage == "design" and row.get("status") == "designed" and "functional_correct" in d:
                designs.append({**base, "item": "design", "artifact": "",
                                "strict": "pass" if d.get("design_correct") else "fail",
                                "new": "pass" if d.get("functional_correct") else "fail",
                                "detail": "; ".join((d.get("missing_lineage") or []) + (d.get("unsound_lineage") or []))})
            specified = row.get("specified") or {}
            if stage != "design" and specified.get("checks"):
                strict = {c.get("id"): c.get("status") for c in strict_checks(root, row["id"])}
                for check in specified["checks"]:
                    if strict.get(check["artifact"]) not in ("pass", "fail"):
                        continue  # ServiceCraft never compared it: nothing to set side by side
                    outputs.append({**base, "item": "output", "artifact": check["artifact"],
                                    "strict": strict.get(check["artifact"], ""), "new": check["status"],
                                    "detail": check.get("difference", "")})
    rng = random.Random(seed)
    picked = []
    for items in (designs, outputs):
        disagree = [x for x in items if x["strict"] != x["new"]]
        agree = [x for x in items if x["strict"] == x["new"]]
        first = rng.sample(disagree, min(len(disagree), size // 2))
        rest = rng.sample(agree, min(len(agree), size - len(first)))
        picked += sorted(first + rest, key=lambda x: (x["run"], x["artifact"]))
    for item in picked:
        item.update(label_a="", label_b="", notes="")
    return picked


SAMPLE_COLUMNS = ["item", "experiment", "run", "case", "method", "condition", "artifact", "strict", "new",
                  "detail", "label_a", "label_b", "notes"]
SELFCHECK_COLUMNS = ["part", "case", "artifact", "check", "expected", "got"]


def run(corpus: Corpus, roots: list[Path], exports: Path, log=print, sample_from: list[Path] | None = None) -> int:
    """The whole rescore; returns a process exit code (0 when every check held).

    `sample_from`: the experiments to draw the labelling sample from (default: all rescored)."""
    exports.mkdir(parents=True, exist_ok=True)
    specs = write_specs(corpus, exports)
    summary = spec.audit_summary(specs)
    log(f"specification: {summary['cases']} cases, {summary['csv_with_unspecified_columns']} of "
        f"{summary['csv_outputs']} reference CSVs and {summary['json_with_unspecified_keys']} of "
        f"{summary['json_outputs']} JSONs hold unspecified columns or keys → {exports}/spec-audit.csv")

    checks = selfcheck.run(specs, corpus.root)
    (exports / "selfcheck.csv").write_text(_csv(checks, SELFCHECK_COLUMNS))
    wrong = [c for c in checks if c["expected"] != c["got"]]
    log(f"self-check: {len(checks) - len(wrong)} of {len(checks)} checks as expected → {exports}/selfcheck.csv")
    if wrong:
        for c in wrong[:20]:
            log(f"  unexpected: {c['part']} {c['case']} {c['artifact']} {c['check']}: "
                f"expected {c['expected']}, got {c['got']}")
        log("stopped: no run was rescored")
        return 1

    for root in roots:
        log(f"{root.name}: {recompute(root, corpus)} runs updated")

    problems = consistency(roots)
    if problems:
        for p in problems[:20]:
            log(f"  inconsistent: {p}")
        log(f"consistency: {len(problems)} strict passes fail the new level")
        return 1
    log("consistency: every strict pass also passes the new level")

    sample = validation_sample(sample_from or roots)
    (exports / "validation-sample.csv").write_text(_csv(sample, SAMPLE_COLUMNS))
    log(f"validation sample: {len(sample)} items → {exports}/validation-sample.csv")
    return 0
