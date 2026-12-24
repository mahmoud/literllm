"""Ported from litellm 1.113.3 tests/unit/llms/openai/test_gpt_reasoning_transformation.py.

litellm's ``config.map_openai_params(..., drop_params=False)`` is literllm's
``providers.openai._map_params``; ``get_supported_openai_params`` is
``providers.openai.supported_params``. literllm has no ``drop_params`` (D6): where an
upstream test drops a value, the port asserts literllm refuses it instead. Keywords
literllm does not accept (``logprobs``, ``verbosity``, ``presence_penalty``, ``user``,
``store``, ``functions``) are left out of the ported rows (D6, D8).
"""

import re

import pytest

import literllm
from literllm._models import model_cost
from literllm.providers import openai

Unsupported = literllm.UnsupportedParamsError


def _map(model, params):
    return openai._map_params(model, params)


def _supported(model):
    return openai.supported_params(model)


def test_gpt5_supports_reasoning_effort():
    assert "reasoning_effort" in _supported("gpt-5")
    assert "reasoning_effort" in _supported("gpt-5-mini")


def test_gpt5_chat_supports_temperature():
    assert _map("gpt-5-chat-latest", {"temperature": 0.3})["temperature"] == 0.3


def test_gpt5_maps_max_tokens():
    params = _map("gpt-5", {"max_tokens": 10})
    assert params["max_completion_tokens"] == 10
    assert "max_tokens" not in params


def test_gpt5_temperature_error():
    with pytest.raises(Unsupported):
        _map("gpt-5", {"temperature": 0.2})


def test_gpt5_unsupported_params_drop():
    assert "top_p" not in _supported("gpt-5")


@pytest.mark.parametrize("model", ["chat-latest", "openai/chat-latest"])
def test_chat_latest_aliases_take_the_gpt5_request_shape(model):
    function_tool = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    name = model.removeprefix("openai/")
    params = _map(name, {"max_tokens": 50, "tools": [function_tool], "tool_choice": "auto"})
    assert params["max_completion_tokens"] == 50
    assert "max_tokens" not in params
    assert params["tool_choice"] == "auto"
    # litellm drops temperature=0.2 under drop_params; literllm refuses it (D6).
    with pytest.raises(Unsupported):
        _map(name, {"temperature": 0.2})


@pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_chat_latest_forwards_only_the_effort_levels_its_row_lists(level):
    if level in model_cost()["chat-latest"]["reasoning_effort_levels"]:
        assert _map("chat-latest", {"reasoning_effort": level})["reasoning_effort"] == level
        return
    with pytest.raises(Unsupported):
        _map("chat-latest", {"reasoning_effort": level})


def test_gpt_chat_latest_keeps_tool_choice_on_providers_without_a_row_that_flags_it():
    function_tool = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    params = _map("gpt-chat-latest", {"tools": [function_tool], "tool_choice": "required"})
    assert params["tool_choice"] == "required"


@pytest.mark.parametrize("model", ["gpt-chat-latest", "my-gpt-chat-latest"])
def test_chat_latest_names_openai_azure_and_foundry_do_not_serve_keep_the_params_they_forwarded(model):
    params = _map(model, {"max_tokens": 50, "stop": ["END"], "top_p": 0.5})
    assert params["max_tokens"] == 50
    assert params["stop"] == ["END"]
    assert params["top_p"] == 0.5


@pytest.mark.parametrize("model", ["gpt-chat-latest", "my-gpt-chat-latest"])
def test_chat_latest_names_openai_does_not_serve_forward_the_effort_and_temperature_they_were_sent(model):
    params = _map(model, {"reasoning_effort": "high", "temperature": 0.2})
    assert params["reasoning_effort"] == "high"
    assert params["temperature"] == 0.2


def test_gpt5_codex_model_detection():
    # literllm has no separate codex family; the gpt-5 classification is what reaches the request.
    assert openai._is_gpt5("gpt-5-codex")
    assert openai._is_gpt5("gpt-5")
    assert openai._is_gpt5("gpt-5-mini")


def test_gpt5_codex_supports_reasoning_effort():
    assert "reasoning_effort" in _supported("gpt-5-codex")


def test_gpt5_codex_maps_max_tokens():
    params = _map("gpt-5-codex", {"max_tokens": 100})
    assert params["max_completion_tokens"] == 100
    assert "max_tokens" not in params


def test_gpt5_codex_temperature_error():
    with pytest.raises(Unsupported, match=re.escape("gpt-5-codex doesn't support temperature=0.7 while reasoning is active")):
        _map("gpt-5-codex", {"temperature": 0.7})


def test_gpt5_codex_temperature_one_allowed():
    assert _map("gpt-5-codex", {"temperature": 1.0})["temperature"] == 1.0


def test_gpt5_codex_unsupported_params_drop():
    for param in ["top_p", "presence_penalty", "frequency_penalty", "logprobs", "top_logprobs"]:
        assert param not in _supported("gpt-5-codex")


def test_gpt5_1_reasoning_effort_none():
    assert "reasoning_effort" in _supported("gpt-5.1")
    assert _map("gpt-5.1", {"reasoning_effort": "none"})["reasoning_effort"] == "none"
    for effort in ["low", "medium", "high"]:
        assert _map("gpt-5.1", {"reasoning_effort": effort})["reasoning_effort"] == effort


def test_gpt5_rejects_reasoning_effort_xhigh_for_other_models():
    with pytest.raises(Unsupported):
        _map("gpt-5.1", {"reasoning_effort": "xhigh"})


def test_gpt5_1_temperature_with_reasoning_effort_none():
    for temp in [0.0, 0.2, 0.5, 0.7, 0.9, 1.0, 1.5, 2.0]:
        params = _map("gpt-5.1", {"temperature": temp, "reasoning_effort": "none"})
        assert params["temperature"] == temp
        assert params["reasoning_effort"] == "none"


def test_gpt5_2_temperature_with_reasoning_effort_none():
    for temp in [0.0, 0.3, 0.7, 1.0, 1.5]:
        params = _map("gpt-5.2", {"temperature": temp, "reasoning_effort": "none"})
        assert params["temperature"] == temp
        assert params["reasoning_effort"] == "none"


def test_gpt5_4_allows_reasoning_effort_xhigh():
    assert _map("gpt-5.4", {"reasoning_effort": "xhigh"})["reasoning_effort"] == "xhigh"


def test_gpt5_4_pro_allows_reasoning_effort_xhigh():
    assert _map("gpt-5.4-pro", {"reasoning_effort": "xhigh"})["reasoning_effort"] == "xhigh"


def test_gpt5_4_mini_allows_reasoning_effort_xhigh():
    assert _map("gpt-5.4-mini", {"reasoning_effort": "xhigh"})["reasoning_effort"] == "xhigh"


def test_gpt5_4_nano_allows_reasoning_effort_xhigh():
    assert _map("gpt-5.4-nano", {"reasoning_effort": "xhigh"})["reasoning_effort"] == "xhigh"


def test_gpt5_4_nano_allows_reasoning_effort_none():
    assert _map("gpt-5.4-nano", {"reasoning_effort": "none"})["reasoning_effort"] == "none"


def test_gpt5_4_mini_allows_reasoning_effort_none():
    assert _map("gpt-5.4-mini", {"reasoning_effort": "none"})["reasoning_effort"] == "none"


def test_gpt5_4_rejects_reasoning_effort_minimal():
    with pytest.raises(Unsupported):
        _map("gpt-5.4", {"reasoning_effort": "minimal"})


def test_gpt5_4_pro_rejects_reasoning_effort_minimal():
    with pytest.raises(Unsupported):
        _map("gpt-5.4-pro", {"reasoning_effort": "minimal"})


def test_gpt5_4_mini_rejects_reasoning_effort_minimal():
    with pytest.raises(Unsupported):
        _map("gpt-5.4-mini", {"reasoning_effort": "minimal"})


def test_gpt5_4_nano_rejects_reasoning_effort_minimal():
    with pytest.raises(Unsupported):
        _map("gpt-5.4-nano", {"reasoning_effort": "minimal"})


def test_gpt5_4_mini_provider_prefixed_rejects_minimal():
    with pytest.raises(Unsupported):
        _map("openai/gpt-5.4-mini", {"reasoning_effort": "minimal"})


def _chat_row_forwards(row, level):
    if level == "max":
        return True
    flag = row.get(f"supports_{level}_reasoning_effort")
    return flag is True if level == "xhigh" else flag is not False


@pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_gpt6_1_sol_forwards_exactly_the_effort_levels_its_map_row_allows(level):
    if _chat_row_forwards(model_cost()["gpt-6.1-sol"], level):
        assert _map("gpt-6.1-sol", {"reasoning_effort": level})["reasoning_effort"] == level
    else:
        with pytest.raises(Unsupported):
            _map("gpt-6.1-sol", {"reasoning_effort": level})


def test_gpt6_1_sol_row_turns_none_and_minimal_off():
    row = literllm.model_cost["gpt-6.1-sol"]
    assert row["supports_none_reasoning_effort"] is False
    assert row["supports_minimal_reasoning_effort"] is False


def _row_without_effort_flags(row):
    return {k: v for k, v in row.items() if not (k.startswith("supports_") and k.endswith("_reasoning_effort"))}


@pytest.mark.parametrize(
    ("flags", "level", "forwarded"),
    [
        ({}, "none", True),
        ({"supports_none_reasoning_effort": False}, "none", False),
        ({"supports_none_reasoning_effort": True}, "none", True),
        ({"supports_minimal_reasoning_effort": False}, "minimal", False),
        ({"supports_max_reasoning_effort": False}, "max", True),
        ({}, "max", True),
        ({}, "xhigh", False),
        ({"supports_xhigh_reasoning_effort": True}, "xhigh", True),
        ({"supports_none_reasoning_effort": False}, "medium", True),
    ],
)
def test_the_row_flags_alone_decide_whether_a_chat_level_is_forwarded(monkeypatch, flags, level, forwarded):
    monkeypatch.setitem(model_cost(), "gpt-6.1-sol", {**_row_without_effort_flags(model_cost()["gpt-6.1-sol"]), **flags})
    if forwarded:
        assert _map("gpt-6.1-sol", {"reasoning_effort": level})["reasoning_effort"] == level
    else:
        with pytest.raises(Unsupported):
            _map("gpt-6.1-sol", {"reasoning_effort": level})


def test_gpt5_minimal_dict_triggers_validation():
    with pytest.raises(Unsupported):
        _map("gpt-5.4-mini", {"reasoning_effort": {"effort": "minimal", "summary": "detailed"}})


def test_gpt5_minimal_dict_accepted_for_supported_model():
    params = _map("gpt-5", {"reasoning_effort": {"effort": "minimal", "summary": "detailed"}})
    assert params["reasoning_effort"] == "minimal"


def test_gpt5_minimal_explicitly_disabled_check():
    for model in ["gpt-5.4-mini", "gpt-5.4-nano", "openai/gpt-5.4-mini", "gpt-5.4", "gpt-5.4-pro"]:
        assert openai._disabled(model, "supports_minimal_reasoning_effort")


def test_is_explicitly_disabled_factory_minimal():
    key = "supports_minimal_reasoning_effort"
    for model in ["gpt-5.4-mini", "gpt-5.4-nano", "openai/gpt-5.4-mini", "gpt-5.4", "gpt-5.4-pro"]:
        assert openai._disabled(model, key)
    assert not openai._disabled("gpt-5.4-turbo-preview", key)


def test_gpt5_unknown_model_passes_through_minimal():
    assert _map("gpt-5.4-turbo-preview", {"reasoning_effort": "minimal"})["reasoning_effort"] == "minimal"


def test_gpt5_5_pro_rejects_reasoning_effort_low():
    with pytest.raises(Unsupported):
        _map("gpt-5.5-pro", {"reasoning_effort": "low"})


def test_gpt5_5_pro_dated_rejects_reasoning_effort_low():
    with pytest.raises(Unsupported):
        _map("gpt-5.5-pro-2026-04-23", {"reasoning_effort": "low"})


def test_gpt5_5_chat_allows_reasoning_effort_low():
    assert _map("gpt-5.5", {"reasoning_effort": "low"})["reasoning_effort"] == "low"


def test_gpt5_unknown_model_passes_through_low():
    assert _map("gpt-5.4-turbo-preview", {"reasoning_effort": "low"})["reasoning_effort"] == "low"


def test_gpt5_low_explicitly_disabled_check():
    key = "supports_low_reasoning_effort"
    assert openai._disabled("gpt-5.5-pro", key)
    assert openai._disabled("gpt-5.5-pro-2026-04-23", key)
    assert not openai._disabled("gpt-5.5", key)
    assert not openai._disabled("gpt-5.4", key)


def test_gpt5_normalizes_reasoning_effort_dict_with_summary():
    params = _map("gpt-5.4", {"reasoning_effort": {"effort": "high", "summary": "detailed"}})
    assert params["reasoning_effort"] == "high"


def test_gpt5_xhigh_dict_triggers_validation():
    with pytest.raises(Unsupported):
        _map("gpt-5.1", {"reasoning_effort": {"effort": "xhigh", "summary": "detailed"}})


def test_gpt5_xhigh_dict_accepted_for_supported_model():
    params = _map("gpt-5.4", {"reasoning_effort": {"effort": "xhigh", "summary": "detailed"}})
    assert params["reasoning_effort"] == "xhigh"


TOOLS = [{"type": "function", "function": {"name": "test", "description": "test"}}]


def test_gpt5_none_dict_with_tools_no_tool_drop():
    params = _map("gpt-5.4", {"reasoning_effort": {"effort": "none", "summary": "detailed"}, "tools": TOOLS})
    assert params["reasoning_effort"] == "none"
    assert params["tools"] == TOOLS


def test_gpt5_none_dict_with_sampling_params_allowed():
    params = _map("gpt-5.1", {"reasoning_effort": {"effort": "none", "summary": "detailed"}, "top_p": 0.9})
    assert params["reasoning_effort"] == "none"
    assert params["top_p"] == 0.9


def test_gpt5_normalizes_reasoning_effort_dict_with_summary_from_optional_params():
    params = _map("gpt-5.4", {"reasoning_effort": {"effort": "medium", "summary": "detailed"}})
    assert params["reasoning_effort"] == "medium"


def test_gpt5_4_passes_through_reasoning_effort_with_tools():
    params = _map("gpt-5.4", {"reasoning_effort": "high", "tools": TOOLS})
    assert params["reasoning_effort"] == "high"
    assert params["tools"] == TOOLS


def test_gpt5_4_keeps_reasoning_effort_when_no_tools():
    assert _map("gpt-5.4", {"reasoning_effort": "high"})["reasoning_effort"] == "high"


def test_gpt5_4_keeps_reasoning_effort_none_with_tools():
    params = _map("gpt-5.4", {"reasoning_effort": "none", "tools": TOOLS})
    assert params["reasoning_effort"] == "none"
    assert params["tools"] == TOOLS


def test_gpt5_2_keeps_reasoning_effort_with_tools():
    params = _map("gpt-5.2", {"reasoning_effort": "high", "tools": TOOLS})
    assert params["reasoning_effort"] == "high"
    assert params["tools"] == TOOLS


def test_gpt5_4_pro_rejects_non_default_temperature():
    with pytest.raises(Unsupported):
        _map("gpt-5.4-pro", {"temperature": 0.5})


def test_gpt5_1_temperature_without_reasoning_effort():
    for temp in [0.0, 0.2, 0.5, 0.7, 0.9, 1.0, 1.5, 2.0]:
        assert _map("gpt-5.1", {"temperature": temp})["temperature"] == temp


def test_gpt5_1_temperature_with_reasoning_effort_other_values():
    for effort in ["low", "medium", "high"]:
        with pytest.raises(Unsupported):
            _map("gpt-5.1", {"temperature": 0.7, "reasoning_effort": effort})
    for effort in ["low", "medium", "high"]:
        params = _map("gpt-5.1", {"temperature": 1.0, "reasoning_effort": effort})
        assert params["temperature"] == 1.0
        assert params["reasoning_effort"] == effort


def test_gpt5_1_temperature_with_reasoning_effort_in_optional_params():
    assert _map("gpt-5.1", {"temperature": 0.5, "reasoning_effort": "none"})["temperature"] == 0.5
    with pytest.raises(Unsupported):
        _map("gpt-5.1", {"temperature": 0.5, "reasoning_effort": "low"})


def test_gpt5_temperature_still_restricted():
    with pytest.raises(Unsupported):
        _map("gpt-5", {"temperature": 0.7})
    assert _map("gpt-5", {"temperature": 1.0})["temperature"] == 1.0


def test_gpt5_2_chat_temperature_restricted():
    for model in ["gpt-5.2-chat", "gpt-5.2-chat-latest"]:
        with pytest.raises(Unsupported):
            _map(model, {"temperature": 0.7})
        assert _map(model, {"temperature": 1.0})["temperature"] == 1.0
    assert _map("gpt-5.2-pro", {"reasoning_effort": "xhigh"})["reasoning_effort"] == "xhigh"


def test_gpt5_2_allows_reasoning_effort_xhigh():
    assert _map("gpt-5.2", {"reasoning_effort": "xhigh"})["reasoning_effort"] == "xhigh"


def test_gpt5_search_model_detection():
    assert openai._is_gpt5_search("gpt-5-search-api")
    assert openai._is_gpt5_search("gpt-5-search-mini-api")
    assert not openai._is_gpt5_search("gpt-5")
    assert not openai._is_gpt5_search("gpt-5-codex")
    assert not openai._is_gpt5_search("gpt-5-mini")


def test_gpt5_search_supported_params():
    supported = _supported("gpt-5-search-api")
    for param in [
        "logit_bias",
        "modalities",
        "prediction",
        "n",
        "seed",
        "temperature",
        "tools",
        "tool_choice",
        "function_call",
        "functions",
        "parallel_tool_calls",
        "audio",
        "reasoning_effort",
    ]:
        assert param not in supported, f"{param} should not be supported for search models"


def test_gpt5_search_has_expected_params():
    # user, store and verbosity are litellm keywords literllm does not accept (D6, D8).
    supported = _supported("gpt-5-search-api")
    for param in [
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "stream_options",
        "web_search_options",
        "service_tier",
        "response_format",
        "extra_headers",
    ]:
        assert param in supported, f"{param} should be supported for search models"


def test_gpt5_search_maps_max_tokens():
    params = _map("gpt-5-search-api", {"max_tokens": 200})
    assert params["max_completion_tokens"] == 200
    assert "max_tokens" not in params


def test_gpt5_rejects_params_unsupported_by_openai():
    for model in ["gpt-5", "gpt-5-mini", "gpt-5-codex", "gpt-5.1", "gpt-5.2"]:
        supported = _supported(model)
        for param in ["logit_bias", "modalities", "prediction", "audio", "web_search_options"]:
            assert param not in supported, f"{param} should not be supported for {model}"


def test_gpt5_1_supports_logprobs_top_p():
    for model in ["gpt-5.1", "gpt-5.2"]:
        assert "top_p" in _supported(model), f"top_p should be supported for {model}"


def test_gpt5_base_does_not_support_logprobs_top_p():
    for model in ["gpt-5", "gpt-5-mini", "gpt-5-codex"]:
        supported = _supported(model)
        for param in ["logprobs", "top_p", "top_logprobs"]:
            assert param not in supported, f"{param} should not be supported for {model}"


def test_gpt5_1_top_p_passthrough():
    assert _map("gpt-5.1", {"top_p": 0.9})["top_p"] == 0.9


def test_gpt5_1_top_p_rejected_with_reasoning_effort():
    with pytest.raises(Unsupported):
        _map("gpt-5.1", {"top_p": 0.9, "reasoning_effort": "high"})


@pytest.mark.parametrize("model", ["gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"])
def test_gpt5_6_forwards_reasoning_effort_max_for_the_responses_bridge(model):
    assert _map(model, {"reasoning_effort": "max"})["reasoning_effort"] == "max"


@pytest.mark.parametrize("model", ["gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"])
def test_gpt5_6_never_advertises_reasoning_effort_max(model):
    row = literllm.model_cost[model]
    assert row.get("supports_max_reasoning_effort") is not True
    assert row.get("supports_xhigh_reasoning_effort") is True


def test_gpt5_forwards_levels_the_chat_gate_does_not_own():
    assert _map("gpt-5.1", {"reasoning_effort": "max"})["reasoning_effort"] == "max"


def test_gpt5_rejects_xhigh_for_models_without_the_flag():
    with pytest.raises(Unsupported):
        _map("gpt-5.1", {"reasoning_effort": "xhigh"})


class TestDefaultReasoningEffortGatesSamplingParams:
    # litellm drops the value under drop_params; literllm refuses it (D6), so "survives"
    # reads as "forwarded" and "dropped" as "refused".
    @pytest.mark.parametrize(
        "model, effort, temperature_survives",
        [
            ("gpt-5.1", None, True),
            ("gpt-5.2", None, True),
            ("gpt-5.4", None, True),
            ("gpt-5.4-nano", None, True),
            ("gpt-5.5", None, False),
            ("gpt-5.6", None, False),
            ("gpt-5.6-terra", None, False),
            ("gpt-5.6-sol", None, False),
            ("gpt-5.6-terra", "none", True),
            ("gpt-5.6-terra", "medium", False),
            ("gpt-5.1", "medium", False),
        ],
    )
    def test_temperature_follows_the_resolved_effort(self, model, effort, temperature_survives):
        params = {"temperature": 0} if effort is None else {"temperature": 0, "reasoning_effort": effort}
        if temperature_survives:
            assert "temperature" in _map(model, params)
        else:
            with pytest.raises(Unsupported):
                _map(model, params)

    @pytest.mark.parametrize("model, top_p_survives", [("gpt-5.1", True), ("gpt-5.6-terra", False)])
    def test_the_same_rule_gates_top_p(self, model, top_p_survives):
        if top_p_survives:
            assert "top_p" in _map(model, {"top_p": 0.5})
        else:
            with pytest.raises(Unsupported):
                _map(model, {"top_p": 0.5})

    def test_an_undeclared_model_is_refused_rather_than_forwarded(self):
        with pytest.raises(Unsupported, match="default_reasoning_effort"):
            _map("gpt-5.6-terra", {"temperature": 0})


class TestACatalogueOlderThanTheCodeDoesNotStripTemperature:
    @staticmethod
    def _map_without_the_key(monkeypatch):
        cost = model_cost()
        for name, entry in list(cost.items()):
            if isinstance(entry, dict) and "default_reasoning_effort" in entry:
                monkeypatch.setitem(cost, name, {k: v for k, v in entry.items() if k != "default_reasoning_effort"})

    @pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-nano"])
    def test_a_pre_feature_catalogue_keeps_the_answer_it_gave_before(self, monkeypatch, model):
        self._map_without_the_key(monkeypatch)
        assert _map(model, {"temperature": 0}).get("temperature") == 0

    @pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.4"])
    def test_the_same_holds_for_the_sampling_params(self, monkeypatch, model):
        self._map_without_the_key(monkeypatch)
        assert _map(model, {"top_p": 0.5}).get("top_p") == 0.5

    def test_once_the_catalogue_declares_the_key_the_conservative_answer_returns(self):
        with pytest.raises(Unsupported):
            _map("gpt-5.6-terra", {"temperature": 0})


def test_gpt_6_astra_takes_the_reasoning_series_request_shape():
    params = _map("gpt-6-astra", {"max_tokens": 100, "reasoning_effort": "max"})
    assert params["max_completion_tokens"] == 100
    assert "max_tokens" not in params
    assert params["reasoning_effort"] == "max"
