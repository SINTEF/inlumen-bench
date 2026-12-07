# Validation plan: score what the task specifies

Status: built in bench 0.4.0 (2026-12-07): `bench rescore`.

Names used in the dashboard and README: `specified` = **requested content matches** (and
`complete_specified` = **fully successful (requested content)**); `functional` = **same data flow**;
ServiceCraft's oracle = **exact match** (and complete success = **fully successful (exact)**); the
strict composition score = **same structure**.

## Why

ServiceCraft's scores compare a run with one reference solution, in exact form:

- **Code.** The oracle requires the reference CSV header in the same order, the same row order, and the
  same JSON keys. In the reference outputs, 396 of 472 CSVs have columns beyond `required_columns`. In
  212 of them, some of those columns are not named in the prompt either (607 columns). All 132
  reference JSON files have keys beyond `required_keys`, and 117 have keys the prompt never names. A
  pipeline can't produce these except by chance.
  - In `full-100-v1.0.2`, inLUMEN passed 128 of 472 CSV checks strictly.
  - Another 245 match the reference on every required column.
- **Design.** Reference steps are matched one to one and edges exactly. Three right designs score as
  wrong:
  - an extra step in between (validation, an explicit join);
  - two steps merged into one;
  - an input reaching a step through a chain.

  On the other hand, "fully correct" ignores bindings (case 015 scores fully correct with 67% of its
  bindings found).

In both parts, the same result in a different form counts as a failure.

## The one step

**One release of the bench, one command:**

```
bench rescore --all
```

It reads the existing runs, needs no model calls and produces every result below. Every rule is
fixed and tested before the command touches a run.

Everything the step adds sits next to ServiceCraft's scores and replaces none of them.

## What the step does

### 1. Extract the specification of each case

For each case it writes `specified.json`, made only from what a method is given (task_graph.json and
prompt.txt):

- **Output columns and keys:** for each output artifact, `required_columns` or `required_keys` plus
  every reference column or key the prompt names (whole-word match, case ignored) in a sentence about
  that output, or anywhere outside the input-file list when it isn't an input column (a quantity the
  prompt defines). Built this way because the prompts list every input column, and those listings
  named most columns of the reference outputs without saying which output holds them.
- **Row order:** ordered when a prompt sentence names the output together with a sort phrase ("sorted
  by …"). A heuristic: an order stated without naming the file is missed, and the rows are then compared
  as a set.
- **Lineage:** for each reference artifact, the inputs and artifacts it is computed from.
- **Strength:** the share of the reference's columns or keys that are specified. An output whose
  specified part is only ids or keys is marked `thin`.

The extraction also writes `exports/spec-audit.csv`, one row per reference output with its specified
and unspecified columns. This is the benchmark audit table for the paper.

### 2. Score outputs (code) at three levels

| Level | Rule | Counts toward a pass |
|---|---|---|
| `strict` | ServiceCraft's oracle, unchanged | yes, the official score |
| `specified` | Every specified column or key is present and its values match within the case's tolerances. Extra columns or keys are allowed. Rows are compared in order only when the prompt states an order, otherwise as a multiset. | yes, the new main score |
| `diagnostic` | For each unspecified reference column, the output column (if any) with the same values under another name | no, reported only |

Completeness: `complete_specified` = executed, every contract holds, and every specified check passes.

### 3. Score designs at three levels

| Level | Rule | Counts toward a pass |
|---|---|---|
| `strict` | The current score: one-to-one steps, exact edges. Renamed "structurally identical". | yes, as now |
| `functional` | 1) every reference artifact is produced; 2) every artifact's producer reads every input and artifact the reference computes it from: directly, through extra steps only, or within a merged step (a Dagster step gets only its direct inputs, so reaching it only through another reference artifact doesn't count); 3) no output depends on a reference artifact whose task isn't upstream of its own (computed after it, or on an independent branch), no merge of independent branches, and no cycles. Checked at step level, so co-products (a model file next to its predictions) are fine. | yes, the new main score |
| `granularity` | step-count difference; extra, merged and split steps; direct reads of raw inputs | no, reported only |

Bindings are covered in `functional`, through lineage.

### 4. Check the scores themselves (runs inside the same step and stops it on any failure)

- **Controls.** Every reference implementation must pass `specified` 100%, and every reference task
  graph must pass `functional` 100%.
- **Perturbations.** The step generates these changes from every case and checks the verdicts:
  - *Code:*
    - an extra column → pass
    - an unspecified column renamed → pass
    - rows shuffled with no order stated → pass
    - a specified value changed → fail
    - a specified column dropped → fail
    - rows shuffled when the prompt states an order → fail
  - *Design:*
    - a validation step inserted → pass
    - two steps merged → pass
    - an input routed through a chain → pass
    - an edge dropped → fail
    - a later artifact read → fail
    - an input dropped → fail
- **Consistency.** Every `strict` pass must also pass the new level. Any exception is listed and stops
  the step.

### 5. Rescore and report

- **Experiments rescored:**
  - `full-100-v1.0.2`
  - `full-100-gptoss-v1.0.2`
  - `composition-100-qwen-v1.0.2`
  - any later experiment
- **The dashboard and the exports show:**
  - strict and new scores side by side, for each method and condition;
  - a per-case "Specification" view with the audit row;
  - the diagnostic and granularity columns;
  - the run zip download, which gains `specified-checks.json` with the first difference of each failed
    check.
- **`exports/validation-sample.csv`:** 30 designs and 30 output checks for hand labelling, weighted
  toward cases where strict and the new score disagree, with links to each run's zip. Labelling is the
  only manual part: it measures how well the scores agree with people, and nothing waits on it.

## What it doesn't do

- No change to inLUMEN or the direct baseline, and no new model runs.
- No LLM judge. Each verdict comes from a rule and names the column, key or edge that decided it.
- No tuning: the rules are fixed and tested before rescoring and are the same for every method. The
  paper says that they were written after first seeing results on this benchmark.

## Decisions taken (change before building if needed)

1. Columns and keys named in the prompt count as specified, not only `required_columns`.
2. Row order is enforced only when the prompt states one.
3. A renamed column whose values match is reported, never counted toward a pass.
4. Designs may add steps, merge steps along a chain and read raw inputs directly. These are reported
   in `granularity`, not marked down. Merging steps of independent branches fails (the prompts forbid
   joining independent branches).
5. The hand-labelling sample is 30 + 30 items, labelled independently by two people.

## Later, outside this step

The **design → code link**: generate code from the composition run's designs and check whether
`functional` designs pass `specified` more often. This needs model calls, so it is a separate
experiment run with the new release.
