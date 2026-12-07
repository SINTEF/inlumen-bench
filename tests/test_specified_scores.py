"""The specified output level, the functional design level and their self-checks."""

import json

from inlumen_bench import selfcheck, spec
from inlumen_bench.design_score import score as design_score
from inlumen_bench.specified import compare_csv, compare_json, score_outputs

PROMPT = """# Demo

2. Available input files

- inputs/data.csv
  Columns present: id, team, points, minutes

3. Required processing behavior

Validate data. Write scores.csv sorted by id. scores.csv contains id, team and the derived rate
(points per minute). summary.json holds total players and the best_team.

4. Dependency and topology requirements

Keep the order.
"""


def _case(tmp_path):
    case = tmp_path / "evaluation/corpus/cases/001_demo"
    (case / "private").mkdir(parents=True)
    (case / "inputs").mkdir()
    (case / "inputs/data.csv").write_text("id,team,points,minutes\n1,a,10,5\n2,b,6,3\n")
    (case / "private/scores.csv").write_text("id,team,rate,points\n1,a,2.0,10\n2,b,2.0,6\n")
    (case / "private/plain.csv").write_text("id,team,points\n1,a,10\n2,b,6\n")
    (case / "private/summary.json").write_text(json.dumps(
        {"total_players": 2, "best_team": "a", "extra": {"teams": 2}}))
    (case / "evaluation.json").write_text(json.dumps({
        "artifacts": [{"path": "scores.csv", "required_columns": ["id"]},
                      {"path": "plain.csv", "required_columns": ["id"]},
                      {"path": "summary.json", "required_keys": []}],
        "oracles": [
            {"id": "scores.csv", "artifact": "scores.csv", "kind": "csv_equals", "reference": "private/scores.csv"},
            {"id": "plain.csv", "artifact": "plain.csv", "kind": "csv_equals", "reference": "private/plain.csv"},
            {"id": "summary.json", "artifact": "summary.json", "kind": "json_equals",
             "reference": "private/summary.json"}]}))
    pipeline = tmp_path / "corpus/pipelines/001_demo"
    pipeline.mkdir(parents=True)
    graph = {"inputs": [{"id": "input:data.csv", "path": "inputs/data.csv"}], "tasks": [
        {"id": "validate", "inputs": ["input:data.csv"], "outputs": ["plain.csv"]},
        {"id": "score", "inputs": ["plain.csv"], "outputs": ["scores.csv"]},
        {"id": "report", "inputs": ["scores.csv"], "outputs": ["summary.json"]}]}
    (pipeline / "task_graph.json").write_text(json.dumps(graph))
    (pipeline / "prompt.txt").write_text(PROMPT)
    return case, graph


def test_the_specification_takes_required_and_prompt_named_columns_but_not_input_lists(tmp_path):
    case, graph = _case(tmp_path)
    s = spec.case_spec(case, graph, PROMPT)["artifacts"]
    # scores.csv: id required; team named with the file; rate defined in the prompt; points only an input column.
    assert s["scores.csv"]["specified"] == ["id", "team", "rate"]
    assert s["scores.csv"]["unspecified"] == ["points"]
    assert s["scores.csv"]["ordered"] and "sorted by id" in s["scores.csv"]["order_evidence"]
    # plain.csv: never described, so its input columns are unspecified.
    assert s["plain.csv"]["specified"] == ["id"] and s["plain.csv"]["thin"]
    # JSON keys: "total players" names total_players; best_team is named; extra and teams are not.
    assert s["summary.json"]["specified"] == ["total_players", "best_team"]


def test_outputs_match_on_the_specified_part_only(tmp_path):
    case, graph = _case(tmp_path)
    s = spec.case_spec(case, graph, PROMPT)
    out = tmp_path / "out"
    out.mkdir()
    (out / "scores.csv").write_text("team,id,rate,bonus\na,1,2.0000000001,x\nb,2,2.0,y\n")
    (out / "plain.csv").write_text("id,TEAM\n2,b\n1,a\n")
    (out / "summary.json").write_text(json.dumps({"total_players": 2, "best_team": "a", "more": 1}))
    result = score_outputs(s, out, case)
    assert [c["status"] for c in result["checks"]] == ["pass", "pass", "pass"]
    assert result["all_pass"] == 1
    plain = next(c for c in result["checks"] if c["artifact"] == "plain.csv")
    assert plain["row_order_matches"] is False and plain["renamed_matches"] == {"team": "TEAM"}


def test_stated_order_and_specified_values_still_fail(tmp_path):
    case, graph = _case(tmp_path)
    s = spec.case_spec(case, graph, PROMPT)["artifacts"]
    out = tmp_path / "out"
    out.mkdir()
    (out / "scores.csv").write_text("id,team,rate\n2,b,2.0\n1,a,2.0\n")
    assert compare_csv(out / "scores.csv", case / "private/scores.csv", s["scores.csv"])["status"] == "fail"
    (out / "summary.json").write_text(json.dumps({"total_players": 3, "best_team": "a"}))
    check = compare_json(out / "summary.json", case / "private/summary.json", s["summary.json"])
    assert check == {"specified_keys": 2, "compared_values": 1, "status": "fail",
                     "difference": "$.total_players: 3, reference 2"}


def test_functional_design_allows_inserted_and_merged_steps_but_not_wrong_lineage(tmp_path):
    _, graph = _case(tmp_path)
    inserted = {"tasks": [
        {"id": "check", "inputs": ["input:data.csv"], "outputs": ["checked.csv"]},
        {"id": "validate", "inputs": ["checked.csv"], "outputs": ["plain.csv"]},
        {"id": "score_report", "inputs": ["plain.csv"], "outputs": ["scores.csv", "summary.json"]}]}
    result = design_score(inserted, graph)
    assert result["design_correct"] == 0 and result["functional_correct"] == 1
    skipped = {"tasks": [  # score reads the raw input instead of the validated data
        {"id": "validate", "inputs": ["input:data.csv"], "outputs": ["plain.csv"]},
        {"id": "score", "inputs": ["input:data.csv"], "outputs": ["scores.csv"]},
        {"id": "report", "inputs": ["scores.csv", "plain.csv"], "outputs": ["summary.json"]}]}
    result = design_score(skipped, graph)
    assert result["functional_correct"] == 0 and result["missing_lineage"] == ["scores.csv<-plain.csv"]
    later = {"tasks": [  # validate reads the report, which comes after it
        {"id": "validate", "inputs": ["input:data.csv", "summary.json"], "outputs": ["plain.csv"]},
        {"id": "score", "inputs": ["plain.csv"], "outputs": ["scores.csv"]},
        {"id": "report", "inputs": ["scores.csv"], "outputs": ["summary.json"]}]}
    result = design_score(later, graph)
    assert result["functional_correct"] == 0 and result["cyclic"]


def test_self_checks_hold_on_a_case(tmp_path):
    case, _ = _case(tmp_path)
    specs = {"001_demo": spec.load_case(tmp_path, "001_demo")}
    checks = selfcheck.run(specs, tmp_path)
    assert checks and all(c["expected"] == c["got"] for c in checks)
    assert {"rows_reversed", "specified_value_changed", "validation_step_inserted", "chain_merged",
            "dependency_dropped", "later_artifact_read"} <= {c["check"] for c in checks}


def test_consistency_flags_a_strict_pass_that_fails_the_new_level():
    rows = [{"id": "r1", "_oracle_checks": [{"id": "a.csv", "status": "pass"}],
             "specified": {"checks": [{"artifact": "a.csv", "status": "fail", "difference": "x"}]}},
            {"id": "r2", "design_score": {"design_correct": 1, "binding_recall": 1.0, "functional_correct": 1}}]
    assert selfcheck.consistency(rows) == ["r1: a.csv passes strict, fails specified (x)"]
