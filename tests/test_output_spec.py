import json

import pytest

from inlumen_bench import output_spec
from inlumen_bench.design import from_task_graph


@pytest.fixture
def corpus(tmp_path):
    case = tmp_path / "evaluation/corpus/cases/002_demo"
    (case / "private/expected").mkdir(parents=True)
    (case / "private/expected/changes.csv").write_text("subject_id,group,score_change\nS1,A,1.5\n")
    (case / "private/expected/report.json").write_text(json.dumps({
        "subjects": 12, "groups": [{"group": "A", "mean": 1.2, "ok": True}],
        "by_cluster": {"0": {"n": 3}, "1": {"n": 4}}, "note": None}))
    (case / "evaluation.json").write_text(json.dumps({"oracles": [
        {"id": "changes.csv", "artifact": "changes.csv", "kind": "csv_equals",
         "reference": "private/expected/changes.csv"},
        {"id": "report.json", "artifact": "report.json", "kind": "json_equals",
         "reference": "private/expected/report.json"}]}))
    return tmp_path


def test_shapes_carry_columns_and_keys_but_no_values(corpus):
    shapes = output_spec.reference_shapes(corpus, "002_demo")
    assert shapes["changes.csv"] == {"format": "csv", "columns": ["subject_id", "group", "score_change"]}
    schema = shapes["report.json"]["schema"]
    assert schema["required"] == ["subjects", "groups", "by_cluster", "note"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["groups"]["items"]["properties"]["ok"] == {"type": "boolean"}
    # Keys that are data (cluster ids) are not listed; their values' shape is.
    assert schema["properties"]["by_cluster"] == {
        "type": "object", "additionalProperties": {
            "type": "object", "required": ["n"], "additionalProperties": False, "properties": {"n": {"type": "number"}}}}
    assert "1.5" not in json.dumps(shapes) and "S1" not in json.dumps(shapes)


def test_apply_tells_the_prompt_and_the_graph(corpus, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "prompt.txt").write_text("Build it.\n")
    (workspace / "provided_graph.json").write_text(json.dumps({
        "title": "t", "inputs": [], "tasks": [{"id": "t1", "inputs": [], "outputs": ["changes.csv", "report.json"]}],
        "artifacts": [{"id": "changes.csv", "path": "changes.csv", "format": "csv", "required_columns": ["subject_id"]},
                      {"id": "report.json", "path": "report.json", "format": "json", "required_columns": []}]}))
    output_spec.apply(workspace, output_spec.reference_shapes(corpus, "002_demo"))

    prompt = (workspace / "prompt.txt").read_text()
    assert prompt.startswith("Build it.") and output_spec.SECTION in prompt
    assert "- `changes.csv`: columns subject_id, group, score_change" in prompt
    assert "groups: list of {" in prompt and "object keyed by data values" in prompt
    design = from_task_graph(json.loads((workspace / "provided_graph.json").read_text()))
    assert design["artifact_columns"]["changes.csv"] == ["subject_id", "group", "score_change"]
    assert design["artifact_schemas"]["report.json"]["required"][0] == "subjects"


def test_inlumen_gets_the_contracts_artifact_rules_but_not_the_layout():
    from inlumen_bench.methods.inlumen import artifact_rules, with_artifact_rules

    contract = ("# Runtime\n\n## Graph\n- Implement every task as one asset.\n\n## Files\n"
                "- Read input files from `SERVICECRAFT_INPUT_DIR`.\n"
                "- Serialize models with `pickle`, as `.pkl`.\n- JSON artifacts must contain only finite numbers.\n\n"
                "## Environment\n- Python 3.11.\n")
    assert artifact_rules(contract) == ["Serialize models with `pickle`, as `.pkl`.",
                                        "JSON artifacts must contain only finite numbers."]
    text = with_artifact_rules("Build it.\n", contract)
    assert text.startswith("Build it.") and "- Serialize models with `pickle`" in text and "asset" not in text
    assert with_artifact_rules("Build it.", "# no files section") == "Build it."


def test_a_rate_limit_waits_what_the_provider_asks_and_longer_each_time():
    from inlumen_bench.llm import RATE_LIMIT_RETRIES, retry_delay

    limited = Exception('HTTP 429: {"metadata":{"raw":"..","retry_after_seconds":12}}')
    delays = [retry_delay(a, limited) for a in range(RATE_LIMIT_RETRIES)]
    assert delays[0] >= 12 and all(b >= a - 1 for a, b in zip(delays, delays[1:])) and max(delays) <= 61
    assert retry_delay(0, Exception("HTTP 502")) < 2
