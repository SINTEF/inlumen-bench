import json
import os
import stat

import httpx
import pytest

from inlumen_bench import config, providers
from inlumen_bench.budget import Budget, BudgetExceeded, Limits
from inlumen_bench.events import Bus, EventLog, read_events
from inlumen_bench.llm import LLMClient, LLMError
from inlumen_bench.methods.base import parse_bundle
from inlumen_bench.providers import ModelRef, Profile
from inlumen_bench.runner import usage_totals
from inlumen_bench.validate import mandatory_artifacts


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv(config.CONFIG_DIR_ENV, str(tmp_path / "cfg"))
    monkeypatch.delenv(config.DATA_DIR_ENV, raising=False)


def test_data_dir_order(tmp_path, monkeypatch):
    assert config.resolve_data_dir().source == "default"
    config.save_config({"data_dir": str(tmp_path / "from-config")})
    assert config.resolve_data_dir().source == "config"
    monkeypatch.setenv(config.DATA_DIR_ENV, str(tmp_path / "from-env"))
    assert config.resolve_data_dir().path == (tmp_path / "from-env").resolve()
    assert config.resolve_data_dir(tmp_path / "flag").source == "flag"


def test_profiles_are_owner_only_and_masked():
    path = providers.upsert_profile(Profile("or", "https://openrouter.ai/api/v1", api_key="sk-or-v1-abcdef123456"))
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    loaded = providers.load_profiles()["or"]
    assert loaded.is_openrouter
    assert "abcdef" not in json.dumps(loaded.masked())


def test_model_ref():
    ref = ModelRef.parse("openrouter:anthropic/claude-sonnet-5.5")
    assert (ref.profile, ref.model) == ("openrouter", "anthropic/claude-sonnet-5.5")
    assert "/" not in ref.slug
    with pytest.raises(ValueError):
        ModelRef.parse("no-profile")


def test_parse_bundle_named_and_unnamed():
    text = "Here:\n```python\n# file: definitions.py\nimport dagster\n```\n```python\n# file: src/helpers.py\nX = 1\n```"
    assert set(parse_bundle(text)) == {"definitions.py", "src/helpers.py"}
    assert set(parse_bundle("```python\nimport dagster\n```")) == {"definitions.py"}
    assert parse_bundle("```python\n# file: ../evil.py\nx\n```") == {}


def test_mandatory_artifacts():
    prompt = "5. Mandatory output artifacts\n\n- `a.csv`\n- `b.json`\n\n6. Execution\n\n- `not_me.csv`\n"
    assert mandatory_artifacts(prompt) == ["a.csv", "b.json"]


def _sse(chunks: list[dict]) -> bytes:
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


def test_streaming_records_usage_cost_and_progress(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, content=_sse([
            {"model": "m-resolved", "choices": [{"delta": {"content": "hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                                       "cost": 0.0012, "prompt_tokens_details": {"cached_tokens": 4}}},
        ]))

    events = EventLog(tmp_path / "events.jsonl", "ep", bus=Bus())
    client = LLMClient(Profile("local", "http://x/v1"), "m", events, transport=httpx.MockTransport(handler))
    result = client.chat([{"role": "user", "content": "hi"}], purpose="test")
    assert result.text == "hello"
    assert seen["auth"] is None  # no key configured → no Authorization header
    assert seen["body"]["stream_options"] == {"include_usage": True}
    assert result.usage["cached_input_tokens"] == 4 and result.cost_usd == 0.0012
    totals = usage_totals(tmp_path / "events.jsonl")
    assert totals["requests"] == 1 and totals["input_tokens"] == 10 and totals["cost_usd"] == 0.0012


def test_missing_usage_is_unavailable_not_zero(tmp_path):
    handler = lambda r: httpx.Response(200, content=_sse([{"choices": [{"delta": {"content": "x"}}]}]))
    events = EventLog(tmp_path / "e.jsonl", "ep", bus=Bus())
    budget = Budget()
    client = LLMClient(Profile("l", "http://x/v1"), "m", events, budget, transport=httpx.MockTransport(handler))
    result = client.chat([], purpose="t")
    assert result.usage is None and result.usage_provenance == "unavailable"
    assert budget.cost_incomplete
    assert usage_totals(tmp_path / "e.jsonl")["usage_unavailable"] == 1


def test_http_error_is_recorded_and_not_retried_for_400(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad model"})

    events = EventLog(tmp_path / "e.jsonl", "ep", bus=Bus())
    client = LLMClient(Profile("l", "http://x/v1"), "m", events, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError):
        client.chat([], purpose="t")
    assert len(calls) == 1
    assert [e["type"] for e in read_events(tmp_path / "e.jsonl")] == ["request_started", "request_failed"]


def test_budget_blocks_next_request():
    budget = Budget(Limits(max_requests=1))
    budget.charge(0.1)
    with pytest.raises(BudgetExceeded):
        budget.check()



def _openrouter(handler_chat, served: dict[str, list[str]]):
    """A mock OpenRouter: endpoint lists from `served` (model -> provider tags), chat via handler_chat."""
    lookups = []

    def handler(request):
        path = request.url.path
        if path.endswith("/endpoints"):
            model = path.split("/models/")[1].removesuffix("/endpoints")
            lookups.append(model)
            if model not in served:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(200, json={"data": {"endpoints": [
                {"provider_name": tag.split("/")[0].title(), "tag": tag} for tag in served[model]]}})
        return handler_chat(request)

    return httpx.MockTransport(handler), lookups


def test_preferred_provider_is_used_only_for_models_it_serves(tmp_path):
    from inlumen_bench import llm

    llm._ROUTING_CACHE.clear()
    bodies = []

    def chat(request):
        bodies.append(json.loads(request.content))
        provider = "Cerebras" if bodies[-1].get("provider") else "DeepInfra"
        return httpx.Response(200, content=_sse([
            {"model": bodies[-1]["model"], "provider": provider, "choices": [{"delta": {"content": "ok"}}]},
            {"provider": provider, "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
        ]))

    transport, lookups = _openrouter(chat, {"openai/gpt-oss-120b": ["deepinfra/fp4", "cerebras/fp16"],
                                            "qwen/qwen3-coder": ["deepinfra/fp8", "novita/fp8"]})
    profile = Profile("openrouter", providers.OPENROUTER_URL, prefer_providers=["cerebras"],
                      extra_body={"model": "ignored"})
    events = EventLog(tmp_path / "e.jsonl", "ep", bus=Bus())
    served = LLMClient(profile, "openai/gpt-oss-120b", events, transport=transport)
    result = served.chat([{"role": "user", "content": "hi"}], purpose="t")
    served.chat([{"role": "user", "content": "again"}], purpose="t")
    assert bodies[0]["provider"] == {"only": ["cerebras"], "allow_fallbacks": False}
    assert bodies[0]["model"] == "openai/gpt-oss-120b"  # the bench's own fields win
    assert result.served_by == "Cerebras"
    assert lookups == ["openai/gpt-oss-120b"]  # looked up once per model
    assert usage_totals(tmp_path / "e.jsonl")["served_by"] == "Cerebras"

    other = LLMClient(profile, "qwen/qwen3-coder", EventLog(None), transport=transport)
    assert other.chat([], purpose="t").served_by == "DeepInfra"
    assert "provider" not in bodies[-1]  # not served by Cerebras: OpenRouter's own routing
    assert llm.provider_routing(profile, "unknown/model", transport) is None
    # Profiles that prefer nothing, and non-OpenRouter endpoints, never look anything up.
    assert llm.provider_routing(Profile("o", providers.OPENROUTER_URL), "m", transport) is None
    assert llm.provider_routing(Profile("l", "http://x/v1", prefer_providers=["cerebras"]), "m", transport) is None
    assert lookups == ["openai/gpt-oss-120b", "qwen/qwen3-coder", "unknown/model"]


def test_failed_provider_lookup_raises_instead_of_routing_elsewhere():
    from inlumen_bench import llm

    llm._ROUTING_CACHE.clear()
    transport = httpx.MockTransport(lambda r: httpx.Response(503, text="down"))
    profile = Profile("openrouter", providers.OPENROUTER_URL, prefer_providers=["cerebras"])
    with pytest.raises(RuntimeError, match="provider lookup"):
        llm.provider_routing(profile, "openai/gpt-oss-120b", transport)
    assert not llm._ROUTING_CACHE  # a failure is not cached


def test_profile_preferences_survive_save_and_old_profiles_load(tmp_path):
    providers.upsert_profile(Profile("or", providers.OPENROUTER_URL, prefer_providers=["cerebras"]))
    assert providers.load_profiles()["or"].prefer_providers == ["cerebras"]
    path = providers.providers_path()
    raw = json.loads(path.read_text())
    del raw["or"]["prefer_providers"], raw["or"]["extra_body"]  # saved before these fields existed
    path.write_text(json.dumps(raw))
    loaded = providers.load_profiles()["or"]
    assert loaded.prefer_providers == [] and loaded.extra_body == {}


def test_client_temperature_is_sent_unless_the_request_sets_its_own(tmp_path):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([{"choices": [{"delta": {"content": "x"}}]}]))

    transport = httpx.MockTransport(handler)
    LLMClient(Profile("l", "http://x/v1"), "m", EventLog(None), transport=transport, temperature=0.1).chat([], purpose="t")
    LLMClient(Profile("l", "http://x/v1"), "m", EventLog(None), transport=transport, temperature=0.1).chat(
        [], purpose="t", temperature=0.7)
    LLMClient(Profile("l", "http://x/v1"), "m", EventLog(None), transport=transport).chat([], purpose="t")
    assert bodies[0]["temperature"] == 0.1 and bodies[1]["temperature"] == 0.7
    assert "temperature" not in bodies[2]  # none set: the provider's default


def test_default_temperature_follows_inlumen():
    from inlumen_bench.runner import CODE_TEMPERATURE, Experiment, default_temperature

    assert default_temperature("code") == CODE_TEMPERATURE and default_temperature("design") is None
    # Experiments saved before the field existed keep what they ran with: no temperature.
    assert Experiment(name="x", cases=[], methods=[], models=[], tracks=[], repetitions=1).temperature is None
    schemas = pytest.importorskip("inlumen.codegen.schemas")
    assert schemas.LLMConfig.model_fields["temperature"].default == CODE_TEMPERATURE


def test_reasoning_effort_is_sent_and_reasoning_text_kept(tmp_path):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=_sse([
            {"choices": [{"delta": {"reasoning": "think "}}]},
            {"choices": [{"delta": {"reasoning": "more", "content": "answer"}, "finish_reason": "stop"}]},
        ]))

    transport = httpx.MockTransport(handler)
    result = LLMClient(Profile("l", "http://x/v1"), "m", EventLog(None), transport=transport,
                       reasoning_effort="medium").chat([], purpose="t")
    LLMClient(Profile("l", "http://x/v1"), "m", EventLog(None), transport=transport).chat([], purpose="t")
    assert bodies[0]["reasoning_effort"] == "medium" and "reasoning_effort" not in bodies[1]
    assert result.text == "answer" and result.reasoning == "think more"


def test_unknown_reasoning_effort_is_refused(tmp_path):
    from inlumen_bench.runner import Experiment, create_experiment

    with pytest.raises(ValueError, match="reasoning effort"):
        create_experiment(tmp_path / "x", None, reasoning_effort="extreme", models=[], methods=[])
    assert Experiment(name="x", cases=[], methods=[], models=[], tracks=[], repetitions=1).reasoning_effort is None
