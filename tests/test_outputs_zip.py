import io
import json
import zipfile

from inlumen_bench import outputs


def _scored_run(root, corpus_root, batch="batch-002"):
    attempt = root / "evaluation" / batch / "output/entries/001-inlumen-m_x-r0/try-00"
    (attempt / "artifacts").mkdir(parents=True)
    (attempt / "artifacts/a.csv").write_text("id,v\n2,1.0\n1,2.0\n")
    (attempt / "artifacts/r.json").write_text(json.dumps({"rows": 3}))
    (attempt / "runtime.log").write_text("ok\n")
    (attempt / "result.json").write_text(json.dumps({"stages": {"oracle": {"checks": [
        {"id": "a", "status": "fail"}, {"id": "r", "status": "fail"}]}}}))
    case = corpus_root / "evaluation/corpus/cases/001_x"
    (case / "private").mkdir(parents=True, exist_ok=True)
    (case / "private/a.csv").write_text("id,v\n1,2.0\n2,1.0\n")
    (case / "private/r.json").write_text(json.dumps({"rows": 5}))
    (case / "evaluation.json").write_text(json.dumps({"oracles": [
        {"id": "a", "artifact": "a.csv", "kind": "csv_equals", "reference": "private/a.csv", "atol": 1e-6, "rtol": 1e-6},
        {"id": "r", "artifact": "r.json", "kind": "json_equals", "reference": "private/r.json"}]}))


def test_a_run_zip_puts_outputs_next_to_their_references(tmp_path):
    root, corpus_root = tmp_path / "exp", tmp_path / "corpus"
    _scored_run(root, corpus_root)
    _scored_run(root, corpus_root, batch="batch-001")  # an older scoring: not used
    assert outputs.latest_try(root, "001-inlumen-m.x-r0").parts[-5] == "batch-002"
    data = outputs.run_zip(root, "001-inlumen-m.x-r0", "001_x", corpus_root)
    archive = zipfile.ZipFile(io.BytesIO(data))
    assert {"outputs/a.csv", "outputs/r.json", "reference/a.csv", "reference/r.json", "oracle-checks.json",
            "result.json", "logs/runtime.log", "README.txt"} <= set(archive.namelist())
    checks = {c["check"]: c for c in json.loads(archive.read("oracle-checks.json"))}
    assert checks["a"]["difference"].startswith("same rows in a different order")
    assert checks["r"]["difference"] == "$.rows: 3, reference 5"


def test_unscored_runs_give_no_zip_and_the_experiment_zip_has_a_folder_per_run(tmp_path):
    root, corpus_root = tmp_path / "exp", tmp_path / "corpus"
    assert outputs.run_zip(root, "001-inlumen-m.x-r0", "001_x", corpus_root) is None
    _scored_run(root, corpus_root)
    data, count = outputs.experiment_zip(root, [("001-inlumen-m.x-r0", "001_x"), ("002-direct", "002_y")],
                                         corpus_root)
    assert count == 1
    assert "001-inlumen-m.x-r0/reference/a.csv" in zipfile.ZipFile(io.BytesIO(data)).namelist()
