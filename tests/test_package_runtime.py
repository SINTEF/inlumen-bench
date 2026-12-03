"""The bridge that runs inLUMEN Task packages as Dagster assets (`bench_inlumen_runtime.py`)."""

import json
import types

from inlumen_bench.package_harness import RUNTIME

PRODUCER = '''
import json, os
from pathlib import Path
out = Path(os.environ["PIPELINE_OUTPUT_DIR"])
(out / "model").mkdir()
(out / "model" / "centroids.json").write_text("[1, 2]")
(out / "clusters.csv").write_text("id,cluster\\n1,0\\n")
'''

CONSUMER = '''
import json, os
from pathlib import Path
inputs = json.loads(Path(os.environ["INLUMEN_INPUT_MANIFEST"]).read_text())["inputs"]
model = next(i for i in inputs if i["name"] == "model")
centroids = (Path(model["path"]) / "centroids.json").read_text()
Path(os.environ["PIPELINE_OUTPUT_DIR"], "profile.json").write_text(centroids)
'''


def _runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVICECRAFT_INPUT_DIR", str(tmp_path / "inputs"))
    monkeypatch.setenv("SERVICECRAFT_OUTPUT_DIR", str(tmp_path / "outputs"))
    module = types.ModuleType("bench_inlumen_runtime")
    exec(compile(RUNTIME, "bench_inlumen_runtime.py", "exec"), module.__dict__)
    return module


def test_a_directory_output_reaches_the_input_inlumen_names_differently(tmp_path, monkeypatch):
    """inLUMEN declares an untyped port's directory as `model` on the producer and reads it
    as `cluster/model.directory` on the consumer: the bridge matches them by port."""
    runtime = _runtime(tmp_path, monkeypatch)
    (tmp_path / "producer.py").write_text(PRODUCER)
    (tmp_path / "consumer.py").write_text(CONSUMER)
    producer = {"data_contract": {"inputs": [], "outputs": [
        {"name": "clusters", "filename": "clusters.csv", "port": "player_clusters", "kind": "table"},
        {"name": "model", "filename": "model", "port": "model", "kind": "directory"}]}}
    consumer = {"data_contract": {"inputs": [
        {"name": "model", "filename": "cluster/model.directory", "kind": "directory", "source_node": "cluster",
         "source_port": "", "connection_id": "cluster:model->profile:model", "target_port": "model"}],
        "outputs": [{"name": "profile", "filename": "profile.json", "port": "output", "kind": "json"}]}}

    produced = runtime.run_package("cluster", tmp_path / "producer.py", producer, {})
    runtime.run_package("profile", tmp_path / "consumer.py", consumer, {"cluster": produced})
    assert json.loads((tmp_path / "outputs" / "profile.json").read_text()) == [1, 2]


def test_an_input_no_producer_output_matches_is_reported(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, monkeypatch)
    (tmp_path / "consumer.py").write_text(CONSUMER)
    consumer = {"data_contract": {"inputs": [
        {"name": "model", "filename": "cluster/model.directory", "source_node": "cluster",
         "connection_id": "cluster:model->profile:model"}], "outputs": []}}
    try:
        runtime.run_package("profile", tmp_path / "consumer.py", consumer, {"cluster": {"other.csv": "x"}})
    except FileNotFoundError as exc:
        assert "cluster produced no artifact model.directory" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
