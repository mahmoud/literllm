"""Port of litellm tests/unit/llms/anthropic/chat/test_anthropic_chat_transformation.py.

``AnthropicConfig`` methods map onto ``literllm.providers.anthropic``:
``calculate_usage`` -> ``_usage``, ``_map_tool_choice`` -> ``_map_tool_choice``,
``map_tool_helper`` -> ``_map_tool``, ``map_web_search_tool`` -> ``_map_web_search``,
``_map_stop_sequences`` -> ``_map_stop``, ``map_openai_params`` -> ``_map_params``
(public keywords only, D6), ``translate_system_message`` -> ``_convert_messages``,
``transform_request`` -> ``chat_request(...).json``, ``transform_response`` ->
``chat_response``.
"""

import pytest

import literllm
from literllm import exceptions
from literllm.providers import anthropic as a

RESPONSE_FORMAT_TOOL_NAME = a.RESPONSE_FORMAT_TOOL_NAME
DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET = a.THINKING_BUDGETS["medium"]


def body(model, messages=None, **params):
    messages = messages if messages is not None else [{"role": "user", "content": "Hello"}]
    return a.chat_request(model, messages, params, api_key="test-key", api_base="https://api.anthropic.com", stream=False).json


def request(model, messages=None, **params):
    messages = messages if messages is not None else [{"role": "user", "content": "Hello"}]
    return a.chat_request(model, messages, params, api_key="test-key", api_base="https://api.anthropic.com", stream=False)


def mapped(model, **params):
    return a._map_params(model, params)[0]


def response(payload, model="claude-sonnet-4-6", messages=None, **params):
    return a.chat_response(model, payload, messages=messages or [], params=params)


def test_response_format_transformation_unit_test():
    response_format_json_schema = {
        "description": "Progress report for the thinking process",
        "properties": {"agent_doing": {"title": "Agent Doing", "type": "string"}},
        "required": ["agent_doing"],
        "title": "ThinkingStep",
        "type": "object",
        "additionalProperties": False,
    }
    out = mapped(
        "claude-3-5-haiku-20241022",
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": response_format_json_schema}},
    )
    tool = [t for t in out["tools"] if t["name"] == RESPONSE_FORMAT_TOOL_NAME][0]
    assert tool["input_schema"]["properties"] == {"agent_doing": {"title": "Agent Doing", "type": "string"}}


def test_anthropic_json_mode_non_streaming_mixed_internal_and_user_tools():
    payload = {
        "model": "claude-3-5-haiku-20241022",
        "content": [
            {"type": "tool_use", "id": "toolu_json", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {"values": {"answer": 42}}},
            {"type": "tool_use", "id": "toolu_user", "name": "get_weather", "input": {"location": "NY"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    r = response(payload, model="claude-3-5-haiku-20241022", response_format={"type": "json_object"})
    msg = r.choices[0].message
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].function.name == "get_weather"
    assert msg.content == '{"answer": 42}'


def test_calculate_usage():
    usage = a._usage(
        {"input_tokens": 3, "cache_creation_input_tokens": 12304, "cache_read_input_tokens": 0, "output_tokens": 550},
        None,
    )
    assert usage.prompt_tokens == 12307
    assert usage.completion_tokens == 550
    assert usage.total_tokens == 12307 + 550
    assert usage.prompt_tokens_details.cached_tokens == 0
    assert usage.prompt_tokens_details.cache_creation_tokens == 12304
    assert usage.cache_creation_input_tokens == 12304
    assert usage.cache_read_input_tokens == 0


def test_calculate_usage_prefers_provider_reported_thinking_tokens():
    usage = a._usage(
        {"input_tokens": 32, "output_tokens": 421, "output_tokens_details": {"thinking_tokens": 372}},
        "",
        {"content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "10"}]},
    )
    assert usage.completion_tokens_details.reasoning_tokens == 372
    assert usage.completion_tokens_details.text_tokens == 49


def test_calculate_usage_provider_thinking_tokens_win_over_visible_reasoning_estimate():
    usage = a._usage(
        {"input_tokens": 50, "output_tokens": 811, "output_tokens_details": {"thinking_tokens": 747}},
        "short visible reasoning that tokenizes to far fewer than 747 tokens",
    )
    assert usage.completion_tokens_details.reasoning_tokens == 747
    assert usage.completion_tokens_details.text_tokens == 64


def test_calculate_usage_sums_provider_thinking_tokens_across_iterations():
    usage = a._usage(
        {
            "input_tokens": 10,
            "output_tokens": 300,
            "iterations": [
                {"input_tokens": 5, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}},
                {"input_tokens": 5, "output_tokens": 200, "output_tokens_details": {"thinking_tokens": 90}},
            ],
        },
        None,
    )
    assert usage.completion_tokens == 300
    assert usage.completion_tokens_details.reasoning_tokens == 150
    assert usage.completion_tokens_details.text_tokens == 150


def test_calculate_usage_falls_back_when_only_some_iterations_report_thinking_tokens():
    usage = a._usage(
        {
            "input_tokens": 10,
            "output_tokens": 300,
            "output_tokens_details": {"thinking_tokens": 240},
            "iterations": [
                {"input_tokens": 5, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}},
                {"input_tokens": 5, "output_tokens": 200},
            ],
        },
        None,
    )
    assert usage.completion_tokens == 300
    assert usage.completion_tokens_details.reasoning_tokens == 240
    assert usage.completion_tokens_details.text_tokens == 60


def test_calculate_usage_reports_unknown_split_when_only_some_iterations_report_thinking_tokens():
    usage = a._usage(
        {
            "input_tokens": 10,
            "output_tokens": 300,
            "iterations": [
                {"input_tokens": 5, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}},
                {"input_tokens": 5, "output_tokens": 200},
            ],
        },
        "",
        {"content": [{"type": "thinking", "thinking": "", "signature": "sig"}]},
    )
    assert usage.completion_tokens == 300
    assert usage.completion_tokens_details.reasoning_tokens is None
    assert usage.completion_tokens_details.text_tokens is None


def test_calculate_usage_reports_unknown_split_when_thinking_ran_without_a_count():
    usage = a._usage(
        {"input_tokens": 32, "output_tokens": 580},
        "",
        {"content": [{"type": "redacted_thinking", "data": "encrypted"}, {"type": "text", "text": "10"}]},
    )
    assert usage.completion_tokens == 580
    assert usage.completion_tokens_details.reasoning_tokens is None
    assert usage.completion_tokens_details.text_tokens is None


def test_calculate_usage_without_thinking_reports_all_output_as_text():
    usage = a._usage(
        {"input_tokens": 32, "output_tokens": 171}, None, {"content": [{"type": "text", "text": "10"}]}
    )
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 171


def test_calculate_usage_ignores_malformed_provider_thinking_tokens():
    usage = a._usage(
        {"input_tokens": 32, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": "not-a-number"}},
        None,
    )
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 100


@pytest.mark.parametrize(
    "usage_object,expected_usage",
    [
        [
            {
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
                "input_tokens": None,
                "output_tokens": 43,
                "server_tool_use": None,
            },
            {"prompt_tokens": 0, "completion_tokens": 43, "total_tokens": 43, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
        ],
        [
            {
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 200,
                "input_tokens": 1,
                "output_tokens": None,
                "server_tool_use": None,
            },
            {
                "prompt_tokens": 1 + 200 + 100,
                "completion_tokens": 0,
                "total_tokens": 1 + 200 + 100,
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 200,
            },
        ],
        [
            {"server_tool_use": {"web_search_requests": 10}},
            {"server_tool_use": {"web_search_requests": 10}},
        ],
    ],
)
def test_calculate_usage_nulls(usage_object, expected_usage):
    usage = a._usage(usage_object, None)
    for k, v in expected_usage.items():
        got = getattr(usage, k)
        if isinstance(v, dict):
            assert {kk: got[kk] for kk in v} == v
        else:
            assert got == v


@pytest.mark.parametrize(
    "usage_object",
    [{"server_tool_use": {"web_search_requests": None}}, {"server_tool_use": None}],
)
def test_calculate_usage_server_tool_null(usage_object):
    usage = a._usage(usage_object, None)
    assert not usage.get("server_tool_use")


def test_map_tool_helper():
    result = a._map_tool({"type": "web_search_20250305", "name": "web_search", "max_uses": 5})
    assert result["name"] == "web_search"
    assert result["max_uses"] == 5


def test_server_tool_use_usage():
    usage = a._usage(
        {
            "input_tokens": 15956,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 567,
            "server_tool_use": {"web_search_requests": 1},
        },
        None,
    )
    assert usage.server_tool_use.web_search_requests == 1


def test_web_search_tool_transformation():
    tool = a._map_web_search({"user_location": {"type": "approximate", "approximate": {"city": "San Francisco"}}})
    assert tool["user_location"]["type"] == "approximate"
    assert tool["user_location"]["city"] == "San Francisco"


@pytest.mark.parametrize("search_context_size, expected_max_uses", [("low", 1), ("medium", 5), ("high", 10)])
def test_web_search_tool_transformation_with_search_context_size(search_context_size, expected_max_uses):
    tool = a._map_web_search(
        {
            "user_location": {"type": "approximate", "approximate": {"city": "San Francisco"}},
            "search_context_size": search_context_size,
        }
    )
    assert tool["user_location"]["type"] == "approximate"
    assert tool["user_location"]["city"] == "San Francisco"
    assert tool["max_uses"] == expected_max_uses


def test_map_tool_choice():
    assert a._map_tool_choice("none")["type"] == "none"


def test_map_tool_choice_string_auto():
    assert a._map_tool_choice("auto")["type"] == "auto"


def test_map_tool_choice_string_required():
    assert a._map_tool_choice("required")["type"] == "any"


def test_map_tool_choice_dict_type_function_with_name():
    result = a._map_tool_choice({"type": "function", "function": {"name": "my_tool"}})
    assert result["type"] == "tool"
    assert result["name"] == "my_tool"


def test_map_tool_choice_dict_type_auto():
    assert a._map_tool_choice({"type": "auto"})["type"] == "auto"


def test_map_tool_choice_dict_type_required():
    assert a._map_tool_choice({"type": "required"})["type"] == "any"


def test_map_tool_choice_dict_type_none():
    assert a._map_tool_choice({"type": "none"})["type"] == "none"


def test_map_tool_choice_dict_type_function_without_name():
    assert a._map_tool_choice({"type": "function"}) is None


def test_pdf_file_input_becomes_anthropic_document():
    file_data = "data:application/pdf;base64,JVBERi0xLjQKJSBQT05H"
    result = body(
        "claude-sonnet-5-5",
        [{"role": "user", "content": [{"type": "file", "file": {"file_data": file_data, "filename": "document.pdf"}}]}],
    )
    assert result["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQKJSBQT05H"},
                }
            ],
        }
    ]


def test_translate_system_message_skips_empty_string_content():
    system, msgs = a._convert_messages("claude-sonnet-4-6", [{"role": "system", "content": ""}, {"role": "user", "content": "Hello"}])
    assert len(system) == 0
    assert all(m["role"] != "system" for m in msgs)


def test_translate_system_message_skips_empty_list_content():
    system, _ = a._convert_messages(
        "claude-sonnet-4-6",
        [
            {
                "role": "system",
                "content": [{"type": "text", "text": ""}, {"type": "text", "text": "Valid content"}, {"type": "text", "text": ""}],
            },
            {"role": "user", "content": "Hello"},
        ],
    )
    assert len(system) == 1
    assert system[0]["text"] == "Valid content"


def test_translate_system_message_preserves_valid_content():
    system, _ = a._convert_messages(
        "claude-sonnet-4-6", [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"}]
    )
    assert len(system) == 1
    assert system[0]["type"] == "text"
    assert system[0]["text"] == "You are a helpful assistant."


def test_translate_system_message_preserves_cache_control():
    system, _ = a._convert_messages(
        "claude-sonnet-4-6",
        [
            {"role": "system", "content": [{"type": "text", "text": "Cached content", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "Hello"},
        ],
    )
    assert len(system) == 1
    assert system[0]["text"] == "Cached content"
    assert system[0]["cache_control"] == {"type": "ephemeral"}


def test_get_max_tokens_for_model_unknown():
    assert a._max_output_tokens("unknown-model-xyz") == 128000


def test_transform_request_injects_dummy_tool_without_tools_param():
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "Calling tool",
            "tool_calls": [{"id": "toolu_test_dummy", "type": "function", "function": {"name": "get_x", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "toolu_test_dummy", "content": "{}"},
    ]
    result = body("claude-3-5-haiku-20241022", messages, max_tokens=256)
    names = [t.get("name") for t in result["tools"] if isinstance(t, dict) and t.get("name") is not None]
    assert "dummy_tool" in names


def test_transform_request_respects_user_max_tokens():
    assert body("claude-3-7-sonnet-20250219", max_tokens=1000)["max_tokens"] == 1000


def test_calculate_usage_completion_tokens_details_always_populated():
    usage = a._usage({"input_tokens": 37, "output_tokens": 248}, None)
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 248
    assert usage.completion_tokens == 248
    assert usage.prompt_tokens == 37
    assert usage.total_tokens == 285


def test_reasoning_effort_maps_to_adaptive_thinking_for_claude_4_6_models():
    effort_map = {"low": "low", "minimal": "low", "medium": "medium", "high": "high", "max": "max"}
    for model in ["claude-opus-4-6-20250514", "claude-sonnet-4-6-20260219"]:
        for effort in ["low", "medium", "high", "minimal", "max"]:
            result = mapped(model, reasoning_effort=effort)
            assert result["thinking"]["type"] == "adaptive"
            assert "budget_tokens" not in result["thinking"]
            assert "reasoning_effort" not in result
            assert result["output_config"]["effort"] == effort_map[effort]


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-opus-4-8", True),
        ("claude-opus-4-6-20260205", True),
        ("claude-opus-4-9", True),
        ("claude-sonnet-5-0", True),
        ("claude-opus-4-20250514", False),
        ("claude-opus-4-5", False),
        ("claude-sonnet-4-5-20250929", False),
        ("claude-3-7-sonnet", False),
        ("claude-3-opus-20240229", False),
        ("gpt-4o", False),
    ],
)
def test_is_adaptive_thinking_model_is_sourced_from_cost_map(model, expected):
    assert a._is_adaptive(model) is expected


def test_get_supported_params_includes_reasoning_for_sonnet_4_6_alias():
    assert "reasoning_effort" in literllm.get_supported_openai_params("claude-sonnet-4-6-20260219", "anthropic")


def test_get_supported_params_includes_reasoning_for_sonnet_4_6_dotted_alias():
    assert "reasoning_effort" in literllm.get_supported_openai_params("claude-sonnet-4.6", "anthropic")


def test_sonnet_4_6_reasoning_effort_to_transform_request_payload():
    result = body("claude-sonnet-4-6-20260219", [{"role": "user", "content": "Think through this carefully."}], reasoning_effort="high")
    assert result["thinking"]["type"] == "adaptive"
    assert "budget_tokens" not in result["thinking"]


def test_reasoning_effort_maps_to_budget_thinking_for_non_opus_4_6():
    for effort, expected_budget in [("low", 1024), ("medium", 2048), ("high", 4096), ("minimal", 1024)]:
        result = mapped("claude-sonnet-4-5-20250929", reasoning_effort=effort)
        assert result["thinking"]["type"] == "enabled"
        assert result["thinking"]["budget_tokens"] == expected_budget
        assert "reasoning_effort" not in result


def test_reasoning_effort_sets_output_config_for_46_models():
    for model in ["claude-opus-4-6-20250514", "claude-sonnet-4-6-20260219"]:
        for effort in ["low", "medium", "high"]:
            assert mapped(model, reasoning_effort=effort)["output_config"]["effort"] == effort


def test_reasoning_effort_minimal_maps_to_low_output_config_for_46():
    assert mapped("claude-opus-4-6-20250514", reasoning_effort="minimal")["output_config"]["effort"] == "low"


def test_reasoning_effort_does_not_set_output_config_for_older_models():
    for model in ["claude-sonnet-4-5-20250929", "claude-3-7-sonnet-20250219", "claude-opus-4-5-20251101"]:
        assert "output_config" not in mapped(model, reasoning_effort="high")


@pytest.mark.parametrize(
    "reasoning_effort_value",
    ["low", {"effort": "low"}, {"effort": "low", "summary": "concise"}, {"effort": "low", "summary": "detailed"}],
)
def test_reasoning_effort_accepts_dict_shape_for_adaptive_model(reasoning_effort_value):
    result = mapped("claude-sonnet-4-6-20260219", reasoning_effort=reasoning_effort_value)
    assert result["thinking"]["type"] == "adaptive"
    assert result["output_config"]["effort"] == "low"


@pytest.mark.parametrize("reasoning_effort_value", ["low", {"effort": "low"}, {"effort": "low", "summary": "concise"}])
def test_reasoning_effort_accepts_dict_shape_for_non_adaptive_model(reasoning_effort_value):
    result = mapped("claude-sonnet-4-5-20250929", reasoning_effort=reasoning_effort_value)
    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] > 0
    assert "output_config" not in result


@pytest.mark.parametrize("bad_value", [{"summary": "concise"}, {"effort": None}, {"effort": 123}])
def test_reasoning_effort_unparseable_dict_is_dropped(bad_value):
    result = mapped("claude-sonnet-4-6-20260219", reasoning_effort=bad_value)
    assert "thinking" not in result
    assert "output_config" not in result


@pytest.mark.parametrize("model", ["claude-opus-4-5-20251101", "claude-opus-4-6-20250514", "claude-sonnet-4-6-20260219", "claude-opus-4-7"])
def test_reasoning_effort_none_omits_thinking_and_output_config(model):
    result = mapped(model, reasoning_effort="none")
    assert "thinking" not in result
    assert "output_config" not in result


@pytest.mark.parametrize("effort", ["disabled", "invalid", ""])
def test_reasoning_effort_garbage_raises_bad_request(effort):
    with pytest.raises(exceptions.BadRequestError):
        mapped("claude-sonnet-4-5-20250929", reasoning_effort=effort)


@pytest.mark.parametrize("effort,expected_budget", [("xhigh", 8192), ("max", 16384)])
def test_reasoning_effort_xhigh_max_maps_to_budget_on_budget_model(effort, expected_budget):
    result = mapped("claude-sonnet-4-5-20250929", reasoning_effort=effort)
    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == expected_budget
    assert "output_config" not in result


def test_reasoning_effort_minimal_floors_at_anthropic_provider_minimum():
    result = mapped("claude-sonnet-4-5-20250929", reasoning_effort="minimal")
    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] >= 1024


@pytest.mark.parametrize(
    ("openai_tier", "anthropic_tier"),
    [("auto", "auto"), ("default", "standard_only"), ("standard_only", "standard_only")],
)
def test_service_tier_reaches_anthropic_request_body(openai_tier, anthropic_tier):
    assert body("claude-sonnet-4-6", service_tier=openai_tier)["service_tier"] == anthropic_tier


@pytest.mark.parametrize("tier", ["flex", "priority", "fast", "scale"])
def test_service_tier_without_anthropic_equivalent_raises_with_drop_params_hint(tier):
    with pytest.raises(exceptions.UnsupportedParamsError, match="drop_params") as exc_info:
        mapped("claude-sonnet-4-6", service_tier=tier)
    assert exc_info.value.status_code == 400


def test_map_openai_params_max_tokens_normalized_to_int():
    assert mapped("claude-3-5-sonnet-20241022", max_tokens=0.7)["max_tokens"] == 1


def test_map_tool_helper_enforces_object_type_when_missing():
    tool = {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for code patterns",
            "parameters": {"properties": {"query": {"type": "string", "description": "Search query"}}, "required": ["query"]},
        },
    }
    original_params = tool["function"]["parameters"].copy()
    result = a._map_tool(tool)
    assert result["input_schema"]["type"] == "object"
    assert "query" in result["input_schema"]["properties"]
    assert tool["function"]["parameters"] == original_params


def test_map_tool_helper_enforces_object_type_when_wrong_type():
    tool = {
        "type": "function",
        "function": {"name": "echo", "description": "Echo input", "parameters": {"type": "string", "description": "The input to echo"}},
    }
    original_params = tool["function"]["parameters"].copy()
    result = a._map_tool(tool)
    assert result["input_schema"]["type"] == "object"
    assert result["input_schema"].get("properties") == {}
    assert tool["function"]["parameters"] == original_params


def test_map_tool_helper_preserves_valid_object_schema():
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
    result = a._map_tool(tool)
    assert result["input_schema"]["type"] == "object"
    assert "city" in result["input_schema"]["properties"]
    assert result["input_schema"]["required"] == ["city"]


def test_map_tool_helper_empty_parameters_get_default():
    result = a._map_tool({"type": "function", "function": {"name": "no_params_tool", "description": "Tool with no parameters"}})
    assert result["input_schema"]["type"] == "object"
    assert result["input_schema"].get("properties") == {}


@pytest.mark.parametrize("params", [{"temperature": 0.5}, {"top_p": 0.9}, {"top_p": 1}])
def test_sampling_params_raise_clean_error_without_drop_params(params):
    with pytest.raises(exceptions.UnsupportedParamsError, match="drop_params"):
        mapped("claude-fable-5", **params)


def test_temperature_1_forwarded_on_models_that_removed_sampling_params():
    assert mapped("claude-fable-5", temperature=1)["temperature"] == 1


@pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-sonnet-4-6"])
def test_sampling_params_forwarded_on_models_that_accept_them(model):
    result = mapped(model, temperature=0.5, top_p=0.9)
    assert result["temperature"] == 0.5
    assert result["top_p"] == 0.9


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "required"}, {"type": "function", "function": {"name": "get_weather"}}],
)
def test_forced_tool_choice_raises_clean_error_on_fable_5_1_without_drop_params(tool_choice):
    with pytest.raises(exceptions.UnsupportedParamsError, match="forced tool use"):
        mapped("claude-fable-5-1", tool_choice=tool_choice)


@pytest.mark.parametrize("tool_choice, expected_type", [("auto", "auto"), ("none", "none")])
def test_unforced_tool_choice_forwarded_on_fable_5_1(tool_choice, expected_type):
    assert mapped("claude-fable-5-1", tool_choice=tool_choice)["tool_choice"]["type"] == expected_type


@pytest.mark.parametrize("model", ["claude-fable-5", "claude-opus-5", "claude-sonnet-5"])
def test_forced_tool_choice_forwarded_on_models_that_support_it(model):
    assert mapped(model, tool_choice="required")["tool_choice"] == {"type": "any"}


def _eager_chat_function(**extra):
    return {
        "name": "write_file",
        "description": "Write a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        **extra,
    }


def _eager_chat_tool(**extra):
    return {"type": "function", "function": _eager_chat_function(), **extra}


@pytest.mark.parametrize("flag", [True, False])
def test_eager_input_streaming_passed_through_from_tool_top_level(flag):
    assert a._map_tool(_eager_chat_tool(eager_input_streaming=flag)) == {
        "name": "write_file",
        "description": "Write a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "type": "custom",
        "eager_input_streaming": flag,
    }


def test_eager_input_streaming_passed_through_from_function():
    mapped_tool = a._map_tool({"type": "function", "function": _eager_chat_function(eager_input_streaming=True)})
    assert mapped_tool["eager_input_streaming"] is True
    assert "eager_input_streaming" not in mapped_tool["input_schema"]


def test_eager_input_streaming_absent_stays_absent():
    assert "eager_input_streaming" not in a._map_tool(_eager_chat_tool())


def test_eager_input_streaming_rejects_non_boolean():
    with pytest.raises(exceptions.BadRequestError, match="eager_input_streaming must be a boolean"):
        a._map_tool(_eager_chat_tool(eager_input_streaming="true"))


@pytest.mark.parametrize(
    "stop_input,expected_output",
    [
        ("stop", ["stop"]),
        (["stop1", "stop2"], ["stop1", "stop2"]),
        ("   ", ["   "]),
        (["stop1", "  ", "stop2"], ["stop1", "  ", "stop2"]),
        (None, None),
    ],
)
def test_map_stop_sequences(stop_input, expected_output):
    # literllm has no drop_params (D6): the drop_params=False rows apply.
    assert a._map_stop(stop_input) == expected_output


@pytest.mark.parametrize("model", ["anthropic/claude-3-sonnet-20240229", "anthropic/claude-3-opus-20240229"])
def test_anthropic_api_max_completion_tokens(wire, model):
    wire.reply(
        json={
            "content": [{"text": "Hi! My name is Claude.", "type": "text"}],
            "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
            "model": "claude-3-5-sonnet-20240620",
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "type": "message",
            "usage": {"input_tokens": 2095, "output_tokens": 503},
        }
    )
    import asyncio

    asyncio.run(
        literllm.acompletion(
            model=model,
            max_completion_tokens=10,
            messages=[{"role": "user", "content": "Hello!"}],
            api_key="test-key",
            api_base=wire.url,
        )
    )
    assert len(wire.requests) == 1
    assert wire.requests[0].json() == {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello!"}]}],
        "max_tokens": 10,
        "model": model.split("/")[-1],
    }



anthropic_chunk_list = [
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "To"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " answer"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " your question about the weather"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " in Boston and Los"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " Angeles today, I'll"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " need to"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " use"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " the"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " get_current_weather"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " function"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " for"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " both"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " cities"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": ". Let"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " me fetch"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " that"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " information"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " for"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " you."},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_12345",
            "name": "get_current_weather",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": ""},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"locat'},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": 'ion": "Bos'},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": 'ton, MA"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_023423423",
            "name": "get_current_weather",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": ""},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": '{"l'},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": "oca"},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": "tio"},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": 'n": "Lo'},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": "s Angel"},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": 'es, CA"}'},
    },
    {"type": "content_block_stop", "index": 2},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 137},
    },
    {"type": "message_stop"},
]


def test_anthropic_tool_streaming():
    import json

    stream = a.ChatStream("claude-3-5-sonnet-20240620", messages=[], params={})
    correct_tool_index = -1
    seen = 0
    for chunk in anthropic_chunk_list:
        for out in stream.feed("data: " + json.dumps(chunk)):
            for tool_use in out.choices[0].delta.tool_calls or []:
                if tool_use.id is not None:
                    correct_tool_index += 1
                assert tool_use.index == correct_tool_index
                seen += 1
    assert seen


def test_extract_response_content_thinking_block_null_thinking():
    payload = {"content": [{"type": "thinking", "thinking": None, "signature": "sig123"}, {"type": "text", "text": "Hello"}]}
    msg = response(payload).choices[0].message
    assert len(msg.thinking_blocks) == 1
    assert "Hello" in msg.content

    payload = {"content": [{"type": "thinking", "signature": "sig456"}, {"type": "text", "text": "World"}]}
    msg = response(payload).choices[0].message
    assert len(msg.thinking_blocks) == 1
    assert "World" in msg.content

    payload = {"content": [{"type": "thinking", "thinking": "Let me think...", "signature": "sig789"}, {"type": "text", "text": "Done"}]}
    msg = response(payload).choices[0].message
    assert len(msg.thinking_blocks) == 1
    assert msg.thinking_blocks[0]["thinking"] == "Let me think..."
    assert "Done" in msg.content


def test_create_json_tool_call_for_response_format():
    custom = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}
    out = mapped("claude-3-5-haiku-20241022", response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": custom}})
    tool = out["tools"][-1]
    assert tool["name"] == "json_tool_call"
    assert tool["input_schema"]["type"] == "object"
    assert tool["input_schema"]["properties"] == custom["properties"]
    assert "additionalProperties" not in tool["input_schema"]


def test_convert_tool_response_to_message_with_values():
    assert a._json_tool_content(['{"values": {"name": "John", "age": 30}}']) == '{"name": "John", "age": 30}'


def test_convert_tool_response_to_message_without_values():
    assert a._json_tool_content(['{"name": "John", "age": 30}']) == '{"name": "John", "age": 30}'


def test_convert_tool_response_to_message_invalid_json():
    assert a._json_tool_content(["invalid json"]) == "invalid json"


def test_sampling_param_gating_driven_by_model_map_flag(monkeypatch):
    monkeypatch.setitem(literllm.model_cost, "claude-zeta-9", {"litellm_provider": "anthropic", "supports_sampling_params": False})
    monkeypatch.setitem(literllm.model_cost, "claude-fable-5-test", {"litellm_provider": "anthropic", "supports_sampling_params": True})
    with pytest.raises(exceptions.UnsupportedParamsError):
        mapped("claude-zeta-9", top_p=0.9)
    assert mapped("claude-fable-5-test", top_p=0.9)["top_p"] == 0.9


def test_forced_tool_choice_gating_driven_by_model_map_flag(monkeypatch):
    monkeypatch.setitem(literllm.model_cost, "claude-zeta-9", {"litellm_provider": "anthropic", "supports_forced_tool_use": False})
    with pytest.raises(exceptions.UnsupportedParamsError, match="forced tool use"):
        mapped("claude-zeta-9", tool_choice="required")


def test_response_format_tool_path_skips_forced_tool_choice_when_unsupported(monkeypatch):
    monkeypatch.setitem(
        literllm.model_cost,
        "claude-test-no-forced-tools",
        {"litellm_provider": "anthropic", "mode": "chat", "supports_forced_tool_use": False},
    )
    result = mapped(
        "claude-test-no-forced-tools",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "test_schema", "schema": {"type": "object", "properties": {"result": {"type": "string"}}}},
        },
    )
    assert "tools" in result
    assert "tool_choice" not in result


@pytest.mark.parametrize(
    ("cost_map_rows", "expected_max_tokens"),
    (
        pytest.param({"anthropic/claude-unit-test@20990101": 1234}, 1234, id="provider-row-fills-unmapped-id"),
        pytest.param(
            {"claude-unit-test": 4321, "anthropic/claude-unit-test@20990101": 1234},
            4321,
            id="unversioned-row-before-provider-row",
        ),
        pytest.param({}, 128000, id="no-row-keeps-default"),
    ),
)
def test_default_max_tokens_reads_unversioned_and_provider_rows_on_every_route(monkeypatch, cost_map_rows, expected_max_tokens):
    for key, max_output_tokens in cost_map_rows.items():
        monkeypatch.setitem(literllm.model_cost, key, {"litellm_provider": "anthropic", "max_output_tokens": max_output_tokens})
    assert body("claude-unit-test@20990101", [{"role": "user", "content": "hi"}])["max_tokens"] == expected_max_tokens


def _effort_error(model, effort):
    try:
        a._validate_output_config(model, {"effort": effort})
    except exceptions.BadRequestError as e:
        return e.message
    return None


@pytest.mark.parametrize(
    "model,level,expected",
    [
        ("claude-opus-4-7", "max", True),
        ("claude-opus-4-7", "xhigh", True),
        ("claude-opus-4-6", "max", True),
        ("claude-opus-4-6", "xhigh", False),
        ("claude-sonnet-4-6", "max", True),
        ("claude-sonnet-4-6", "xhigh", False),
    ],
)
def test_supports_effort_level_handles_provider_prefixes(model, level, expected):
    assert (_effort_error(model, level) is None) is expected


@pytest.mark.parametrize(
    "model,effort,expect_error",
    [
        ("claude-opus-4-6", "max", False),
        ("claude-sonnet-4-6", "max", False),
        ("claude-opus-4-7", "max", False),
        ("claude-opus-4-5-20251101", "max", True),
        ("claude-sonnet-4-5", "max", True),
        ("claude-opus-4-7", "xhigh", False),
        ("claude-opus-4-6", "xhigh", True),
        ("claude-sonnet-4-6", "xhigh", True),
        ("claude-opus-4-5-20251101", "high", False),
        ("claude-haiku-4-5", "low", False),
        ("claude-opus-4-5-20251101", None, False),
    ],
)
def test_validate_effort_for_model_centralises_per_model_gating(model, effort, expect_error):
    err = _effort_error(model, effort)
    if expect_error:
        assert err is not None
        assert effort in err
        assert model in err
    else:
        assert err is None


def _rf(schema, name="out"):
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}


def test_anthropic_structured_output_beta_header():
    req = request(
        "claude-sonnet-4-5-20250929",
        [{"role": "user", "content": "What is the capital of France?"}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "final_output",
                "strict": True,
                "schema": {
                    "properties": {"agent_doing": {"title": "Agent Doing", "type": "string"}},
                    "required": ["agent_doing"],
                    "title": "ThinkingStep",
                    "type": "object",
                    "additionalProperties": False,
                },
            },
        },
    )
    assert "structured-outputs-2025-11-13" in req.headers["anthropic-beta"]


@pytest.mark.parametrize("model_name", ["claude-opus-4-8", "claude-opus-4-6-20260205", "claude-opus-4-5-20251101", "claude-opus-4.5-20251101"])
def test_opus_uses_native_structured_output(model_name):
    out = mapped(
        model_name,
        response_format=_rf(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"],
                "additionalProperties": False,
            },
            "test_schema",
        ),
    )
    assert out["output_format"]["type"] == "json_schema"
    assert "tools" not in out
    assert "tool_choice" not in out


@pytest.mark.parametrize(
    ("field_schema", "native"),
    [
        ({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, True),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, False),
        ({"anyOf": [{"type": "object"}, {"type": "null"}]}, False),
    ],
    ids=["closed-object", "dict-field", "nullable-dict-field"],
)
def test_dict_fields_take_the_json_tool_on_a_native_structured_output_model(field_schema, native):
    out = mapped("claude-opus-4-8", response_format=_rf({"type": "object", "properties": {"field": field_schema}, "required": ["field"]}))
    assert ("output_format" in out) is native
    assert ([tool["name"] for tool in out.get("tools", [])] == ["json_tool_call"]) is not native


_DICT_FIELD = {"type": "object", "properties": {"field": {"type": "object", "additionalProperties": {"type": "integer"}}}, "required": ["field"]}


@pytest.mark.parametrize(
    ("model", "thinking_params"),
    [
        ("claude-opus-4-8", {"reasoning_effort": "low"}),
        ("claude-opus-4-8", {"reasoning_effort": "none"}),
        ("claude-sonnet-5-5", {}),
        ("claude-opus-4-8", {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]}),
    ],
    ids=["reasoning-effort", "reasoning-effort-none", "model-without-forced-tools", "caller-tools"],
)
def test_dict_fields_keep_native_output_when_the_json_tool_would_not_be_forced(model, thinking_params):
    # The thinking= row is dropped: literllm does not accept thinking (D6).
    out = mapped(model, response_format=_rf(_DICT_FIELD), **thinking_params)
    assert "output_format" in out
    assert "json_tool_call" not in [tool["name"] for tool in out.get("tools", [])]


def test_dict_fields_take_the_unforced_json_tool_on_a_default_thinking_model():
    out = mapped("claude-opus-5", response_format=_rf(_DICT_FIELD))
    assert "output_format" not in out
    assert "tool_choice" not in out
    assert [(tool["name"], tool["input_schema"]["properties"]["field"]) for tool in out["tools"]] == [
        ("json_tool_call", {"type": "object", "additionalProperties": {"type": "integer"}})
    ]


def test_non_structured_output_model_uses_tool_workaround():
    out = mapped(
        "claude-3-5-sonnet-20241022",
        response_format=_rf(
            {"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"], "additionalProperties": False},
            "test_schema",
        ),
    )
    assert "output_format" not in out
    assert "tools" in out
    assert "tool_choice" in out


def _weather_tool(**params_extra):
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"], **params_extra},
        },
    }


def test_anthropic_strict_parameter_passthrough():
    tools = mapped("claude-sonnet-4-5-20250929", tools=[_weather_tool(strict=True)])["tools"]
    assert len(tools) == 1
    assert tools[0]["input_schema"]["strict"] is True


def test_anthropic_strict_not_present():
    tools = mapped("claude-sonnet-4-5-20250929", tools=[_weather_tool()])["tools"]
    assert len(tools) == 1
    assert "strict" not in tools[0]["input_schema"]


def _md(metadata):
    # litellm's litellm_params["metadata"] is literllm's metadata keyword.
    return body("claude-3-5-sonnet-20241022", [{"role": "user", "content": "hi"}], metadata=metadata)


def test_metadata_only_user_id_passes_through():
    assert _md({"user_id": "abc123"}).get("metadata") == {"user_id": "abc123"}


def test_metadata_extra_keys_are_stripped():
    assert _md({"user_id": "abc123", "extra_key": "val"}).get("metadata") == {"user_id": "abc123"}


def test_metadata_without_user_id_is_dropped():
    assert "metadata" not in _md({"only_other_key": "val"})


def test_metadata_user_id_from_litellm_params_strips_extras():
    assert _md({"user_id": "abc123", "trace_id": "xyz"}).get("metadata") == {"user_id": "abc123"}


@pytest.mark.parametrize("user_id", [12345, {"id": "abc123"}, ["abc123"]])
def test_metadata_non_string_user_id_is_skipped_instead_of_raising(user_id):
    assert "metadata" not in _md({"user_id": user_id})


@pytest.mark.parametrize(
    ("model", "thinking_params", "forced"),
    [
        ("claude-opus-5", {}, False),
        ("claude-sonnet-5", {}, False),
        ("claude-haiku-5-5", {}, False),
        ("claude-fable-5", {"reasoning_effort": "none"}, False),
        ("claude-opus-4-8", {}, True),
        ("claude-haiku-5-5", {"reasoning_effort": "none"}, True),
    ],
    ids=[
        "opus-5-default-thinking",
        "sonnet-5-default-thinking",
        "haiku-5-5-default-thinking",
        "fable-5-always-on-reasoning-effort-none",
        "opus-4-8-default-off",
        "haiku-5-5-reasoning-effort-none",
    ],
)
def test_response_format_tool_is_forced_only_when_the_model_will_not_think(monkeypatch, model, thinking_params, forced):
    # set_native_structured_output(model, None): force the tool path; thinking= rows dropped (D6).
    entry = dict(a.model_info(model, "anthropic") or {"litellm_provider": "anthropic"})
    entry["supports_native_structured_output"] = False
    monkeypatch.setitem(literllm.model_cost, model, entry)
    request_body = body(
        model,
        [{"role": "user", "content": "Name the capital of France."}],
        response_format=_rf({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, "capital"),
        **thinking_params,
    )
    assert [tool["name"] for tool in request_body["tools"]] == ["json_tool_call"]
    assert (request_body.get("tool_choice") == {"name": "json_tool_call", "type": "tool"}) is forced
    assert request_body["tools"][0].get("description") == (None if forced else a.RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION)


def test_anthropic_tool_with_image():
    import json

    b64_data = "iVBORw0KGgoAAAANSUhEu6U3//C9t/fKv5wDgpP1r5796XwC4zyH1D565bHGDqbY85AMb0nIQe+u3J390Xbtb9XgXxcK0/aqRXpdYcwgARbCN03FJk"
    messages = [
        {"content": [{"type": "text", "text": "go to github ryanhoangt by browser"}], "role": "user"},
        {
            "content": [{"type": "text", "text": "I'll help you navigate to the GitHub profile."}],
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 1,
                    "function": {"arguments": '{"code": "goto(\'https://github.com/ryanhoangt\')"}', "name": "browser"},
                    "id": "tooluse_UxfOQT6jRq-SvoQ9La_1sA",
                    "type": "function",
                }
            ],
        },
        {
            "content": [
                {"type": "text", "text": "[Action executed successfully.]"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_data}"}},
            ],
            "role": "tool",
            "tool_call_id": "tooluse_UxfOQT6jRq-SvoQ9La_1sA",
            "name": "browser",
        },
    ]
    _, result = a._convert_messages("claude-sonnet-4-5-20250929", messages)
    assert b64_data in json.dumps(result)


def test_anthropic_map_openai_params_tools_and_json_schema():
    import json

    out = mapped(
        "claude-sonnet-4-5-20250929",
        response_format={
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "properties": {"question": {"title": "Question", "type": "string"}, "answer": {"title": "Answer", "type": "string"}},
                    "required": ["question", "answer"],
                    "title": "RFormat",
                    "type": "object",
                    "additionalProperties": False,
                },
                "name": "RFormat",
                "strict": True,
            },
        },
        tools=[_weather_tool()],
        tool_choice="required",
    )
    assert "Question" in json.dumps(out)


def test_anthropic_map_openai_params_tools_with_defs():
    tool = mapped(
        "claude-sonnet-4-5-20250929",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "create_user",
                    "description": "Create a user from provided profile data.",
                    "parameters": {
                        "type": "object",
                        "properties": {"user": {"$ref": "#/$defs/User"}},
                        "required": ["user"],
                        "$defs": {
                            "User": {
                                "type": "object",
                                "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                                "required": ["name", "email"],
                            }
                        },
                    },
                },
            }
        ],
    )["tools"][0]
    assert tool["input_schema"]["properties"]["user"]["$ref"] == "#/$defs/User"
    assert tool["input_schema"]["$defs"]["User"]["properties"]["name"]["type"] == "string"


@pytest.mark.parametrize("model", ["claude-opus-4-7", "claude-haiku-4-5-20251001"])
def test_get_supported_params_reports_sampling_params_only_when_the_request_keeps_them(model):
    supported = literllm.get_supported_openai_params(model, "anthropic")
    try:
        sent = mapped(model, temperature=1, top_p=0.5)
    except exceptions.UnsupportedParamsError:
        # No drop_params (D6): a refused top_p is the pair litellm would drop.
        sent = mapped(model, temperature=1)
    assert ("temperature" in supported) == ("temperature" in sent)
    assert ("top_p" in supported) == ("top_p" in sent)


_FIXED_SAMPLING_ROUTES = ("anthropic/claude-sonnet-5-5", "anthropic/claude-opus-4-8")


def _ok_reply(wire):
    wire.reply(
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-4-8",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )


def _completion(wire, model, temperature):
    return literllm.completion(
        model=model, messages=[{"role": "user", "content": "hi"}], temperature=temperature, api_key="test-key", api_base=wire.url
    )


@pytest.mark.parametrize("model", _FIXED_SAMPLING_ROUTES)
def test_completion_accepts_temperature_one_on_models_that_removed_sampling_params(wire, model):
    _ok_reply(wire)
    assert _completion(wire, model, 1).choices[0].message.content == "ok"


@pytest.mark.parametrize("model", _FIXED_SAMPLING_ROUTES)
def test_completion_refuses_other_temperatures_naming_the_one_accepted_value(wire, model):
    _ok_reply(wire)
    with pytest.raises(exceptions.UnsupportedParamsError, match="Only temperature=1 is supported"):
        _completion(wire, model, 0.5)
    assert wire.requests == []


UNFLAGGED_CLAUDE = "claude-opus-4-7"
FLAGGED_CLAUDE = "claude-opus-4-8"
REMINDER_TEXT = "<system-reminder>Answer with exactly one word.</system-reminder>"
CACHED_SYSTEM_BLOCK = {"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}


def _reminder_conversation():
    return [
        {"role": "system", "content": [dict(CACHED_SYSTEM_BLOCK)]},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "assistant", "content": "Second answer"},
        {"role": "user", "content": "Third question"},
    ]


def _texts(message):
    return [block["text"] for block in message["content"] if block.get("type") == "text"]


def test_chat_unflagged_model_converts_mid_conversation_system_to_user_turn():
    result = body(UNFLAGGED_CLAUDE, _reminder_conversation())
    assert result["system"] == [CACHED_SYSTEM_BLOCK]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    assert _texts(result["messages"][2]) == ["Second question", a.CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


def test_chat_flagged_model_keeps_mid_conversation_system_in_messages():
    result = body(FLAGGED_CLAUDE, _reminder_conversation())
    assert result["system"] == [CACHED_SYSTEM_BLOCK]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]
    assert result["messages"][3] == {"role": "system", "content": [{"type": "text", "text": REMINDER_TEXT}]}


def test_chat_flagged_model_moves_system_after_the_user_turn_it_precedes():
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "user", "content": "Second question"},
    ]
    result = body(FLAGGED_CLAUDE, messages)
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "system"]
    assert _texts(result["messages"][2]) == ["Second question"]
    assert _texts(result["messages"][3]) == [REMINDER_TEXT]


def test_chat_flagged_model_converts_system_with_no_following_user_turn():
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "system", "content": REMINDER_TEXT},
    ]
    result = body(FLAGGED_CLAUDE, messages)
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    assert _texts(result["messages"][2]) == [a.CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


# --- tool name sanitization (litellm's per-request reverse map is rebuilt
# from the same params by ``tool_name_reverse_map``) ---

BAD = "actions/download-job-logs-for-workflow-run"
GOOD = "actions_download-job-logs-for-workflow-run"


def _fn_tool(name, description=None):
    fn = {"name": name, "parameters": {"type": "object", "properties": {}}}
    if description is not None:
        fn["description"] = description
    return {"type": "function", "function": fn}


def test_basic_sanitize_anthropic_tool_name_replaces_invalid_chars():
    assert (
        a._basic_sanitize_tool_name("github_openapi_mcp-actions/download-job-logs-for-workflow-run")
        == "github_openapi_mcp-actions_download-job-logs-for-workflow-run"
    )
    assert a._basic_sanitize_tool_name("foo.bar:baz qux") == "foo_bar_baz_qux"
    assert a._basic_sanitize_tool_name("plain_tool-1") == "plain_tool-1"
    assert a._basic_sanitize_tool_name("") == ""
    assert len(a._basic_sanitize_tool_name("a/" * 200)) <= 128


def test_build_anthropic_tool_name_maps_no_collisions():
    forward, reverse = a.build_tool_name_maps(["fine_name", BAD, "pulls/list-files"])
    assert forward == {BAD: GOOD, "pulls/list-files": "pulls_list-files"}
    assert reverse == {v: k for k, v in forward.items()}
    assert "fine_name" not in forward
    assert "fine_name" not in reverse


def test_build_anthropic_tool_name_maps_disambiguates_collision_with_existing_valid():
    forward, reverse = a.build_tool_name_maps(["foo_bar", "foo/bar"])
    assert "foo_bar" not in forward
    assert forward["foo/bar"] == "foo_bar_2"
    assert reverse == {"foo_bar_2": "foo/bar"}


def test_build_anthropic_tool_name_maps_disambiguates_two_rewrites_to_same_target():
    forward, reverse = a.build_tool_name_maps(["foo/bar", "foo.bar"])
    assert forward["foo/bar"] == "foo_bar"
    assert forward["foo.bar"] == "foo_bar_2"
    assert reverse["foo_bar"] == "foo/bar"
    assert reverse["foo_bar_2"] == "foo.bar"


def test_build_anthropic_tool_name_maps_three_way_collision():
    forward, reverse = a.build_tool_name_maps(["foo_bar", "foo/bar", "foo.bar"])
    assert "foo_bar" not in forward
    assert forward["foo/bar"] == "foo_bar_2"
    assert forward["foo.bar"] == "foo_bar_3"
    assert reverse == {"foo_bar_2": "foo/bar", "foo_bar_3": "foo.bar"}


def test_build_anthropic_tool_name_maps_reverse_order_collision():
    forward, reverse = a.build_tool_name_maps(["foo/bar", "foo_bar"])
    assert "foo_bar" not in forward
    assert forward["foo/bar"] == "foo_bar_2"
    assert reverse == {"foo_bar_2": "foo/bar"}


def test_build_anthropic_tool_name_maps_duplicate_originals():
    forward, reverse = a.build_tool_name_maps(["foo/bar", "foo/bar"])
    assert forward == {"foo/bar": "foo_bar"}
    assert reverse == {"foo_bar": "foo/bar"}


def test_map_openai_params_does_not_pollute_optional_params_with_internal_keys():
    for key in body("claude-sonnet-4", tools=[_fn_tool(BAD)]):
        assert not key.startswith("_")


def test_map_openai_params_no_maps_when_all_names_already_valid():
    for key in body("claude-sonnet-4", tools=[_fn_tool("plain_tool")]):
        assert not key.startswith("_anthropic_tool_name")


def test_rewrite_tool_names_in_messages_uses_forward_map():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": BAD, "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    out = a._rewrite_tool_names_in_messages(messages, {BAD: GOOD})
    assert messages[1]["tool_calls"][0]["function"]["name"] == BAD
    assert out[1]["tool_calls"][0]["function"]["name"] == GOOD
    assert out[0] is messages[0]
    assert out[2] is messages[2]


def test_rewrite_tool_names_in_messages_leaves_unmapped_names_alone():
    messages = [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "foo_bar", "arguments": "{}"}}]}]
    out = a._rewrite_tool_names_in_messages(messages, {"foo/bar": "foo_bar_2"})
    assert out[0]["tool_calls"][0]["function"]["name"] == "foo_bar"
    assert messages[0]["tool_calls"][0]["function"]["name"] == "foo_bar"


def test_rewrite_tool_names_in_messages_with_tool_calls_and_none_function_call():
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "foo/bar", "arguments": "{}"}}],
            "function_call": None,
        }
    ]
    out = a._rewrite_tool_names_in_messages(messages, {"foo/bar": "foo_bar"})
    assert out[0]["tool_calls"][0]["function"]["name"] == "foo_bar"
    assert out[0]["function_call"] is None
    assert messages[0]["tool_calls"][0]["function"]["name"] == "foo/bar"


def test_sanitize_tool_names_in_request_does_not_mutate_caller_tool_dicts():
    caller_tool = {"type": "custom", "name": BAD, "input_schema": {"type": "object", "properties": {}}}
    caller_tools = [caller_tool]
    optional_params = {"tools": caller_tools}
    forward, _ = a._sanitize_tool_names_in_request(optional_params)
    assert optional_params["tools"][0]["name"] == forward[BAD]
    assert caller_tool["name"] == BAD
    assert caller_tools[0] is caller_tool


def _tool_use_reply(name, input_=None):
    return {
        "id": "msg_x",
        "model": "claude-sonnet-4",
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [{"type": "tool_use", "id": "toolu_1", "name": name, "input": input_ or {}}],
    }


def test_transform_parsed_response_reverse_maps_tool_names():
    import json

    out = response(_tool_use_reply(GOOD, {"job_id": 123}), model="claude-sonnet-4", tools=[_fn_tool(BAD)])
    tcs = out.choices[0].message.tool_calls
    assert len(tcs) == 1
    assert tcs[0].function.name == BAD
    assert json.loads(tcs[0].function.arguments) == {"job_id": 123}


def test_transform_parsed_response_does_not_rewrite_unmapped_names():
    out = response(_tool_use_reply("foo_bar"), model="claude-sonnet-4", tools=[_fn_tool("foo_bar"), _fn_tool("foo/bar")])
    assert out.choices[0].message.tool_calls[0].function.name == "foo_bar"


def test_transform_parsed_response_no_reverse_map_is_noop():
    out = response(_tool_use_reply("plain_tool"), model="claude-sonnet-4")
    assert out.choices[0].message.tool_calls[0].function.name == "plain_tool"


def test_transform_request_does_not_leak_internal_keys_into_body():
    import re as _re

    data = body(
        "claude-sonnet-4",
        [{"role": "user", "content": "go"}],
        tools=[_fn_tool("github_openapi_mcp-actions/download-job-logs-for-workflow-run", "d"), _fn_tool("plain_tool", "d")],
    )
    for key in data:
        assert not key.startswith("_")
    for tool in data["tools"]:
        assert _re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", tool["name"])
    sent_names = {t["name"] for t in data["tools"]}
    assert "github_openapi_mcp-actions_download-job-logs-for-workflow-run" in sent_names
    assert "plain_tool" in sent_names
    rmap = a.tool_name_reverse_map("claude-sonnet-4", {"tools": [_fn_tool("github_openapi_mcp-actions/download-job-logs-for-workflow-run", "d"), _fn_tool("plain_tool", "d")]})
    assert rmap["github_openapi_mcp-actions_download-job-logs-for-workflow-run"] == "github_openapi_mcp-actions/download-job-logs-for-workflow-run"
    assert "plain_tool" not in rmap


def test_transform_request_no_reverse_map_when_all_names_valid():
    params = {"tools": [_fn_tool("plain_tool", "d")]}
    assert body("claude-sonnet-4", [{"role": "user", "content": "go"}], **params)["tools"][0]["name"] == "plain_tool"
    assert a.tool_name_reverse_map("claude-sonnet-4", params) == {}


def test_transform_request_sanitizes_tool_choice_named_tool():
    data = body(
        "claude-sonnet-4",
        [{"role": "user", "content": "go"}],
        tools=[_fn_tool(BAD)],
        tool_choice={"type": "function", "function": {"name": BAD}},
    )
    assert data["tool_choice"]["type"] == "tool"
    assert data["tool_choice"]["name"] == GOOD
    assert data["tools"][0]["name"] == GOOD


def test_transform_request_rewrites_tool_names_in_history():
    messages = [
        {"role": "user", "content": "logs please"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "toolu_old", "type": "function", "function": {"name": BAD, "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "toolu_old", "content": "..."},
        {"role": "user", "content": "again"},
    ]
    data = body("claude-sonnet-4", messages, tools=[_fn_tool(BAD)])
    names = [b["name"] for m in data["messages"] if isinstance(m["content"], list) for b in m["content"] if b.get("type") == "tool_use"]
    assert names
    assert all(n == GOOD for n in names)


def test_sanitize_tool_names_in_request_skips_hosted_tools():
    optional_params = {
        "tools": [
            {"type": "web_search_20250305", "name": "web_search"},
            {"type": "custom", "name": BAD, "input_schema": {"type": "object", "properties": {}}},
        ]
    }
    forward, reverse = a._sanitize_tool_names_in_request(optional_params)
    assert forward == {BAD: GOOD}
    assert reverse == {GOOD: BAD}
    assert optional_params["tools"][0]["name"] == "web_search"
    assert optional_params["tools"][1]["name"] == GOOD


def test_sanitize_tool_names_in_request_no_tools_is_noop():
    assert a._sanitize_tool_names_in_request({}) == ({}, {})
    assert a._sanitize_tool_names_in_request({"tools": []}) == ({}, {})


# --- JSON mode answers: AnthropicConfig.convert_tool_response_to_message maps
# onto ``_json_tool_content``; ResponseFormatSchema onto ``_anthropic_envelope.schema_of`` ---
import json
import sys
from collections.abc import Mapping
from itertools import chain
from types import SimpleNamespace
from typing import Final, cast


def convert_tool_response_to_message(tool_calls, response_format_schema=None):
    content = a._json_tool_content([tc["function"].get("arguments") for tc in tool_calls], response_format_schema)
    return None if content is None else SimpleNamespace(content=content)


def response_format_schema(document):
    from literllm.providers import _anthropic_envelope

    return _anthropic_envelope.schema_of(document)


def test_convert_tool_response_to_message_no_arguments():
    """Test converting a tool response with no arguments"""
    tool_calls = [
        dict(
            id="test_id",
            type="function",
            function=dict(name="json_tool_call"),
            index=0,
        )
    ]

    message = convert_tool_response_to_message(tool_calls=tool_calls)

    assert message is None


_RISK_SCHEMA: Final = {
    "$defs": {"Owner": {"title": "Owner", "type": "object", "properties": {"team": {"type": "string"}}}},
    "title": "RiskAssessment",
    "type": "object",
    "properties": {
        "tier": {"title": "Tier", "type": "integer"},
        "summary": {"title": "Summary", "type": "string"},
        "owner": {"$ref": "#/$defs/Owner"},
    },
    "required": ["tier", "summary"],
}
_RISK_OBJECT: Final = {"tier": 3, "summary": "Two-hour read-only window on the loyalty APIs"}
_PERSON_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}
_OPTIONAL_FIELDS_SCHEMA: Final = {
    "type": "object",
    "properties": {"note": {"type": "string"}, "score": {"type": "integer"}},
}
_TREE_SCHEMA: Final = {
    "type": "object",
    "properties": {"value": {"type": "integer"}, "child": {"type": "object"}},
    "required": ["value"],
}
_OPEN_SCORE_SCHEMA: Final = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "additionalProperties": True,
}
_VALUES_SCHEMA: Final = {"type": "object", "properties": {"values": {"type": "array"}}, "required": ["values"]}
_REMOTE_REF_SCHEMA: Final = {**_PERSON_SCHEMA, "$ref": "https://schemas.example.com/person.json"}
_LOOSE_SCHEMA: Final = {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}}}
_CLOSED_CONTACT_SCHEMA: Final = {**_LOOSE_SCHEMA, "additionalProperties": False}
_CONTACT: Final = {"name": "Ada", "email": "ada@example.com"}
_NAMED_BOOK_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "author": {"type": "string"}},
            "required": ["title", "author"],
            "additionalProperties": False,
        },
    },
    "required": ["name", "parameters"],
    "additionalProperties": False,
}
_NAMED_BOOK: Final = {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"title": "Dune", "author": "Frank Herbert"}}
_RECURSIVE_NODE_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "title": {"type": "string"},
        "parent": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
    },
    "required": ["id", "title"],
}
_CHILD_WITHOUT_TITLE: Final = {"id": "child-7", "parent": {"id": "root-1", "title": "Root", "parent": None}}
_JSON_OBJECT_MODE_SCHEMA: Final = {"type": "object", "properties": {}, "additionalProperties": True}
_SUMMARY_PROPERTIES: Final = {"summary": {"type": "string"}}
_PER_USER_SCHEMA: Final = {
    "type": "object",
    "properties": _SUMMARY_PROPERTIES,
    "additionalProperties": {"type": "object"},
}
_PER_USER_PATTERN_SCHEMA: Final = {
    "type": "object",
    "properties": _SUMMARY_PROPERTIES,
    "patternProperties": {"^user_": {"type": "object"}},
}
_PER_USER_ANSWER: Final = {"user_1": {"summary": "likes tea", "visits": 3}}


def _schema(document: dict[str, object]) :
    schema = response_format_schema(document)
    assert schema is not None
    return schema


def _json_tool_call(arguments: object) :
    return [
        dict(
            id="toolu_1",
            type="function",
            function=dict(
                name=RESPONSE_FORMAT_TOOL_NAME, arguments=json.dumps(arguments)
            ),
            index=0,
        )
    ]


@pytest.mark.parametrize(
    "schema, tool_input, expected_content",
    [
        pytest.param(
            _RISK_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _RISK_OBJECT},
            _RISK_OBJECT,
            id="name_and_parameters_envelope",
        ),
        pytest.param(_RISK_SCHEMA, {"input": _RISK_OBJECT}, _RISK_OBJECT, id="input_wrapper"),
        pytest.param(_RISK_SCHEMA, {"arguments": _RISK_OBJECT}, _RISK_OBJECT, id="arguments_wrapper"),
        pytest.param(
            _PERSON_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"name": "Ada", "age": 36}},
            {"name": "Ada", "age": 36},
            id="envelope_key_shared_with_a_schema_property",
        ),
        pytest.param(
            _OPTIONAL_FIELDS_SCHEMA,
            {"input": {"score": 7}},
            {"score": 7},
            id="wrapper_around_an_all_optional_schema",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"parameter": {"value": _RISK_OBJECT}},
            _RISK_OBJECT,
            id="two_level_envelope",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"parameter_name": "RiskAssessment", "parameter_value": _RISK_OBJECT},
            _RISK_OBJECT,
            id="string_label_beside_the_wrapper",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"$FUNCTION_NAME": RESPONSE_FORMAT_TOOL_NAME, "PARAMETER_VALUE": _RISK_OBJECT},
            _RISK_OBJECT,
            id="foreign_tool_name_key_beside_the_wrapper",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"note": "read-only window", **_RISK_OBJECT},
            {"note": "read-only window", **_RISK_OBJECT},
            id="string_label_beside_schema_keys",
        ),
        pytest.param(
            {**_RISK_SCHEMA, "required": "tier"},
            {"parameter_name": "RiskAssessment", "parameter_value": _RISK_OBJECT},
            {"parameter_name": "RiskAssessment", "parameter_value": _RISK_OBJECT},
            id="string_label_when_required_is_malformed",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": json.dumps(_RISK_OBJECT)},
            _RISK_OBJECT,
            id="tool_name_envelope_holding_encoded_json",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"tier": 1, "parameters": _RISK_OBJECT},
            {"tier": 1, "parameters": _RISK_OBJECT},
            id="schema_key_beside_a_wrapper_key",
        ),
        pytest.param(
            _RECURSIVE_NODE_SCHEMA,
            _CHILD_WITHOUT_TITLE,
            _CHILD_WITHOUT_TITLE,
            id="recursive_schema_keeps_the_answer_over_its_complete_parent",
        ),
        pytest.param(
            {**_RISK_SCHEMA, "$schema": 5},
            {"input": _RISK_OBJECT},
            _RISK_OBJECT,
            id="non_string_dollar_schema",
        ),
        pytest.param(
            _OPEN_SCORE_SCHEMA,
            {"meta": {"score": 7}, "label": "keep"},
            {"meta": {"score": 7}, "label": "keep"},
            id="valid_answer_with_extra_keys_and_a_schema_shaped_nested_object",
        ),
        pytest.param(_VALUES_SCHEMA, {"values": [1, 2]}, {"values": [1, 2]}, id="values_is_a_schema_property"),
        pytest.param(
            _REMOTE_REF_SCHEMA,
            {"input": {"name": "Ada", "age": 36}},
            {"name": "Ada", "age": 36},
            id="remote_ref_schema_falls_back_to_key_matching",
        ),
        pytest.param(
            _CLOSED_CONTACT_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _CONTACT},
            _CONTACT,
            id="tool_name_envelope_when_the_schema_lists_no_required_keys",
        ),
        pytest.param(
            _LOOSE_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _CONTACT},
            _CONTACT,
            id="tool_name_envelope_on_an_open_schema",
        ),
        pytest.param(_NAMED_BOOK_SCHEMA, _NAMED_BOOK, _NAMED_BOOK, id="accepted_answer_whose_name_is_the_tool_name"),
        pytest.param(
            _LOOSE_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "email": "ada@example.com"},
            {"name": RESPONSE_FORMAT_TOOL_NAME, "email": "ada@example.com"},
            id="tool_name_value_without_a_nested_object_stays",
        ),
        pytest.param(_RISK_SCHEMA, _RISK_OBJECT, _RISK_OBJECT, id="plain_schema_object"),
        pytest.param(
            _TREE_SCHEMA,
            {"value": 1, "child": {"value": 2}},
            {"value": 1, "child": {"value": 2}},
            id="schema_object_whose_property_holds_a_schema_shaped_object",
        ),
        pytest.param(_RISK_SCHEMA, {"input": {"tier": 3}}, {"tier": 3}, id="inner_object_missing_required_key"),
        pytest.param(_RISK_SCHEMA, {"values": {"tier": 2}}, {"tier": 2}, id="values_wrapper_missing_required_key"),
        pytest.param(
            _RISK_SCHEMA,
            {"first": _RISK_OBJECT, "second": _RISK_OBJECT},
            {"first": _RISK_OBJECT, "second": _RISK_OBJECT},
            id="two_candidate_objects",
        ),
        pytest.param(
            _OPTIONAL_FIELDS_SCHEMA,
            {"meta": {"source": "change-request"}},
            {"meta": {"source": "change-request"}},
            id="inner_object_without_schema_keys",
        ),
        pytest.param(
            _JSON_OBJECT_MODE_SCHEMA,
            {"input": _RISK_OBJECT},
            {"input": _RISK_OBJECT},
            id="json_object_mode_without_schema_properties",
        ),
        pytest.param(
            _JSON_OBJECT_MODE_SCHEMA,
            {"values": _RISK_OBJECT},
            _RISK_OBJECT,
            id="json_object_mode_values_wrapper",
        ),
        pytest.param(
            _JSON_OBJECT_MODE_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _RISK_OBJECT},
            _RISK_OBJECT,
            id="json_object_mode_tool_name_envelope",
        ),
        pytest.param(_PER_USER_SCHEMA, _PER_USER_ANSWER, _PER_USER_ANSWER, id="key_allowed_by_additional_properties"),
        pytest.param(
            _PER_USER_PATTERN_SCHEMA, _PER_USER_ANSWER, _PER_USER_ANSWER, id="key_allowed_by_pattern_properties"
        ),
        pytest.param(_OPEN_SCORE_SCHEMA, {"input": {"score": 7}}, {"input": {"score": 7}}, id="key_allowed_by_true"),
        pytest.param(
            {**_PER_USER_SCHEMA, "required": ["summary"]},
            {"input": {"summary": "likes tea"}},
            {"summary": "likes tea"},
            id="allowed_key_on_a_schema_with_required_keys",
        ),
        pytest.param(
            _PER_USER_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"summary": "likes tea"}},
            {"summary": "likes tea"},
            id="tool_name_envelope_on_a_schema_allowing_extra_keys",
        ),
        pytest.param(
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["payload"]},
            {"payload": {"id": "abc", "rows": 3}},
            {"payload": {"id": "abc", "rows": 3}},
            id="key_listed_only_in_required",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": {"input": _RISK_OBJECT}},
            _RISK_OBJECT,
            id="tool_name_envelope_around_an_input_wrapper",
        ),
        pytest.param(
            _PER_USER_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _PER_USER_ANSWER},
            _PER_USER_ANSWER,
            id="tool_name_envelope_around_an_answer_with_one_allowed_key",
        ),
    ],
)
def test_convert_tool_response_to_message_unwraps_only_an_unambiguous_schema_envelope(
    schema: dict, tool_input: dict, expected_content: dict
):
    message = convert_tool_response_to_message(
        tool_calls=_json_tool_call(tool_input),
        response_format_schema=_schema(schema),
    )

    assert message is not None
    assert json.loads(message.content) == expected_content


def test_convert_tool_response_to_message_keeps_non_ascii_text_in_an_unwrapped_answer():
    answer = {"tier": 3, "summary": "Hôtel Lutetia, 東京"}

    message = convert_tool_response_to_message(
        tool_calls=_json_tool_call({"input": answer}),
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert "Hôtel Lutetia, 東京" in message.content
    assert json.loads(message.content) == answer


def test_convert_tool_response_to_message_answer_with_a_lone_surrogate_stays_utf8_encodable():
    answer = {"tier": 3, "summary": "smile \ud83d end"}

    message = convert_tool_response_to_message(
        tool_calls=_json_tool_call({"input": answer}),
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert json.loads(message.content.encode("utf-8")) == answer


_TOO_DEEP_TO_DECODE: Final = "[" * 100_000 + "]" * 100_000


@pytest.mark.parametrize(
    "arguments",
    [json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": _TOO_DEEP_TO_DECODE}), _TOO_DEEP_TO_DECODE],
    ids=["encoded_inner_object", "whole_arguments"],
)
def test_convert_tool_response_to_message_keeps_arguments_too_deep_to_decode(arguments: str):
    message = convert_tool_response_to_message(
        tool_calls=[
            dict(
                id="toolu_1",
                type="function",
                function=dict(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert message.content == arguments


@pytest.mark.parametrize("arguments", ["[1, 2]", '"x"', "5"])
def test_convert_tool_response_to_message_keeps_a_non_object_answer_as_written(arguments: str) -> None:
    message: Final = convert_tool_response_to_message(
        tool_calls=[
            dict(
                id="toolu_1",
                type="function",
                function=dict(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=None,
    )

    assert message is not None
    assert message.content == arguments


_DEEPLY_NESTED: Final = "[" * 300 + "]" * 300


@pytest.mark.parametrize(
    "arguments, schema, expected",
    [
        pytest.param('{"values": ' + _DEEPLY_NESTED + "}", None, _DEEPLY_NESTED, id="values_answer"),
        pytest.param(
            '{"name": "json_tool_call", "parameters": {"tier": ' + _DEEPLY_NESTED + ', "summary": "x"}}',
            _RISK_SCHEMA,
            '{"tier": ' + _DEEPLY_NESTED + ', "summary": "x"}',
            id="envelope",
        ),
    ],
)
def test_convert_tool_response_to_message_unwraps_a_deeply_nested_answer(
    arguments: str, schema: dict[str, object] | None, expected: str
) -> None:
    message = convert_tool_response_to_message(
        tool_calls=[
            dict(
                id="toolu_1",
                type="function",
                function=dict(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=None if schema is None else _schema(schema),
    )

    assert message is not None
    assert message.content == expected


_DIGITS_PAST_THE_INT_LIMIT: Final = "1" * (sys.get_int_max_str_digits() + 1)


@pytest.mark.parametrize(
    "arguments, schema, expected",
    [
        pytest.param('{"values": [1e400, "\u00e9"]}', None, '[1e400, "\\u00e9"]', id="values_number_past_a_float"),
        pytest.param(
            '{"values": [' + _DIGITS_PAST_THE_INT_LIMIT + "]}",
            None,
            "[" + _DIGITS_PAST_THE_INT_LIMIT + "]",
            id="values_integer_past_the_digit_limit",
        ),
        pytest.param('{"count":-1e400}', None, '{"count": -1e400}', id="schemaless_answer_number_past_a_float"),
        pytest.param(
            '{"values": [1e400, -1E-400, 0e-400]}',
            None,
            "[1e400, -1E-400, 0.0]",
            id="values_numbers_past_a_float_both_ways",
        ),
        pytest.param(
            '{"name": "json_tool_call", "parameters": {"tier": 2.5e-400, "summary": "x"}}',
            _RISK_SCHEMA,
            '{"tier": 2.5e-400, "summary": "x"}',
            id="envelope_number_below_a_float",
        ),
        pytest.param(
            '{"name": "json_tool_call", "parameters": {"tier": 1e400, "summary": "\u00e9"}}',
            _RISK_SCHEMA,
            '{"tier": 1e400, "summary": "\u00e9"}',
            id="envelope_number_past_a_float",
        ),
        pytest.param(
            '{"tier":' + _DIGITS_PAST_THE_INT_LIMIT + ',"summary":"x"}',
            _RISK_SCHEMA,
            '{"tier": ' + _DIGITS_PAST_THE_INT_LIMIT + ', "summary": "x"}',
            id="answer_integer_past_the_digit_limit",
        ),
    ],
)
def test_convert_tool_response_to_message_keeps_out_of_range_numbers_as_the_model_wrote_them(
    arguments: str, schema: dict[str, object] | None, expected: str
):
    message = convert_tool_response_to_message(
        tool_calls=[
            dict(
                id="toolu_1",
                type="function",
                function=dict(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=None if schema is None else _schema(schema),
    )

    assert message is not None
    assert message.content == expected


@pytest.mark.parametrize(
    "blocks, expected",
    [
        pytest.param(
            ('{"tier": 1e400}', '{"summary": "x"}'), '{"tier": 1e400, "summary": "x"}', id="number_past_a_float_first"
        ),
        pytest.param(
            ('{"summary": "x"}', '{"tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}"),
            '{"summary": "x", "tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="integer_past_the_digit_limit_last",
        ),
        pytest.param(
            (
                '{"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 1e400}',
                '{"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": "x"}',
            ),
            '{"tier": 1e400, "summary": "x"}',
            id="named_field_number_past_a_float_first",
        ),
        pytest.param(
            (
                ' {"$PARAMETER_NAME":"summary","$PARAMETER_VALUE":"Jos\u00e9"} ',
                '{"$PARAMETER_NAME":"tier","$PARAMETER_VALUE":' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            ),
            '{"summary": "Jos\u00e9", "tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="compact_named_field_integer_past_the_digit_limit_last",
        ),
    ],
)
def test_convert_tool_response_to_message_joins_split_fields_keeping_out_of_range_numbers_as_written(
    blocks: tuple[str, ...], expected: str
):
    message = convert_tool_response_to_message(
        tool_calls=[
            dict(
                id=f"toolu_{index}",
                type="function",
                function=dict(name=RESPONSE_FORMAT_TOOL_NAME, arguments=block),
                index=index,
            )
            for index, block in enumerate(blocks)
        ],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert message.content == expected


@pytest.mark.parametrize(
    "document",
    [
        {"type": "object", "properties": ["tier", "summary"]},
        {"type": "object", "properties": "tier"},
        ["tier", "summary"],
    ],
    ids=["properties_list", "properties_string", "schema_list"],
)
def test_response_format_schema_rejects_a_malformed_schema(document: object):
    assert response_format_schema(document) is None




def _resolve_json_mode_non_streaming(json_mode, tool_calls, response_format_schema=None):
    assert json_mode is True
    replacement, remaining, extra = a._resolve_json_mode(tool_calls, response_format_schema)
    return (None if replacement is None else SimpleNamespace(content=replacement)), remaining, extra

def test_json_mode_with_user_tool_call_unwraps_the_envelope_into_content():
    user_tool_call: Final = dict(
        id="toolu_user",
        type="function",
        function=dict(name="lookup_change_window", arguments='{"system": "ledger"}'),
        index=1,
    )

    replacement, remaining_tool_calls, extra_content = _resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=[*_json_tool_call({"input": _RISK_OBJECT}), user_tool_call],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert replacement is None
    assert remaining_tool_calls == [user_tool_call]
    assert extra_content is not None
    assert json.loads(extra_content) == _RISK_OBJECT


_SPLIT_RISK_SCHEMA: Final = {
    "title": "RiskAssessment",
    "type": "object",
    "properties": {
        "tier": {"type": "integer"},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "score": {"type": "integer"},
        "summary": {"type": "string"},
        "affected_systems": {"type": "array", "items": {"type": "string"}},
        "findings": {"type": "array", "items": {"type": "object"}},
        "rollback_plan": {"type": "string"},
        "requires_downtime": {"type": "boolean"},
    },
    "required": [
        "tier",
        "risk_level",
        "score",
        "summary",
        "affected_systems",
        "findings",
        "rollback_plan",
        "requires_downtime",
    ],
}
_SPLIT_RISK_OBJECT: Final = {
    "tier": 1,
    "risk_level": "high",
    "score": 78,
    "summary": "Migrating loyalty-points ledger DB to managed cloud with weekend read-only cutover; financial data, high risk.",
    "affected_systems": ["Loyalty-points ledger DB", "Loyalty rewards API", "Reporting/analytics pipeline"],
    "findings": [
        {
            "title": "Financial data integrity risk",
            "severity": "high",
            "detail": "Loyalty points are monetary-equivalent; any sync error causes customer-facing balance discrepancies.",
        },
        {
            "title": "Weekend support coverage",
            "severity": "low",
            "detail": "Reduced staff availability over weekend may delay incident response if issues arise.",
        },
    ],
    "rollback_plan": "Keep old cluster live/read-only; revert DNS/connection strings to original cluster if migration fails.",
    "requires_downtime": True,
}
# Block shape captured from vertex_ai/claude-sonnet-5 tool emulation on 2026-10-13, one tool_use block per field
_SPLIT_RISK_BLOCKS: Final = tuple(
    {"$FUNCTION_NAME": "RiskAssessment", "$PARAMETER_NAME": name, "$PARAMETER_VALUE": value}
    for name, value in _SPLIT_RISK_OBJECT.items()
)
_CONTACT_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
    "required": ["name", "email"],
}
_OPTIONAL_CONTACT_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "email": {"type": "string"}, "phone": {"type": "string"}},
}
_FLAGS_SCHEMA: Final = {
    "type": "object",
    "properties": {"urgent": {"type": "boolean"}, "reviewed": {"type": "boolean"}},
    "required": ["urgent", "reviewed"],
}


def _json_tool_calls(*blocks: object) :
    return list(chain.from_iterable(_json_tool_call(block) for block in blocks))


@pytest.mark.parametrize(
    "schema, blocks, expected_content",
    [
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": _RISK_OBJECT["tier"]},
                {"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": _RISK_OBJECT["summary"]},
            ),
            _RISK_OBJECT,
            id="name_and_value_keys_only",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            (
                {"function": "Contact", "parameter_name": "name", "parameter_value": "Ada"},
                {"function": "Contact", "parameter_name": "email", "parameter_value": "ada@example.com"},
            ),
            {"name": "Ada", "email": "ada@example.com"},
            id="string_values_beside_a_repeated_label",
        ),
        pytest.param(
            _FLAGS_SCHEMA,
            ({"field": "urgent", "value": True}, {"field": "reviewed", "value": True}),
            {"urgent": True, "reviewed": True},
            id="every_field_holds_the_same_value",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"field": "name", "value": "unknown"}, {"field": "email", "value": "unknown"}),
            {"name": "unknown", "email": "unknown"},
            id="every_field_holds_the_same_string",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"name": "unknown"}, {"email": "unknown"}),
            {"name": "unknown", "email": "unknown"},
            id="one_partial_object_per_field",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({}, {"name": "unknown"}, {"email": "unknown"}),
            {"name": "unknown", "email": "unknown"},
            id="empty_object_then_one_partial_object_per_field",
        ),
        pytest.param(
            _OPTIONAL_CONTACT_SCHEMA,
            ({"name": "Ada", "email": "ada@example.com"}, {"phone": "555-0100"}),
            {"name": "Ada", "email": "ada@example.com", "phone": "555-0100"},
            id="partial_objects_of_uneven_size_on_a_schema_with_no_required_list",
        ),
    ],
)
def test_json_tool_blocks_that_each_name_one_schema_property_become_one_object(
    schema: dict[str, object], blocks: tuple[object, ...], expected_content: dict[str, object]
):
    replacement, remaining_tool_calls, extra_content = _resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=_json_tool_calls(*blocks),
        response_format_schema=_schema(schema),
    )

    assert replacement is not None
    assert replacement.content == json.dumps(expected_content)
    assert remaining_tool_calls == []
    assert extra_content is None


@pytest.mark.parametrize(
    "schema, blocks",
    [
        pytest.param(_RISK_SCHEMA, ({"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3},), id="one_field_alone"),
        pytest.param(
            _RISK_SCHEMA,
            ({"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3}, {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 4}),
            id="same_property_named_twice",
        ),
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3},
                {"$PARAMETER_NAME": "color", "$PARAMETER_VALUE": "red"},
            ),
            id="property_the_schema_does_not_declare",
        ),
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3},
                {"parameter_name": "summary", "parameter_value": "Read-only window"},
            ),
            id="blocks_with_different_keys",
        ),
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3, "note": "first"},
                {"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": "Read-only window", "note": "second"},
            ),
            id="two_keys_that_could_hold_the_value",
        ),
        pytest.param(
            _RISK_SCHEMA,
            ({"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3}, ["summary", "Read-only window"]),
            id="block_that_is_not_an_object",
        ),
        pytest.param(
            _PERSON_SCHEMA,
            ({"name": "name", "age": 1}, {"name": "age", "age": 2}),
            id="blocks_keyed_by_schema_properties",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"name": "Ada"}, {"name": "Grace"}),
            id="partial_objects_that_repeat_a_field",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"name": "Ada"}, {"nickname": "A"}),
            id="partial_object_with_a_key_the_schema_does_not_declare",
        ),
    ],
)
def test_json_tool_blocks_that_are_not_one_field_each_keep_the_first_block(
    schema: dict[str, object], blocks: tuple[object, ...]
):
    replacement, remaining_tool_calls, extra_content = _resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=_json_tool_calls(*blocks),
        response_format_schema=_schema(schema),
    )

    assert replacement is not None
    assert json.loads(replacement.content) == blocks[0]
    assert remaining_tool_calls == []
    assert extra_content is None


def test_json_mode_with_user_tool_call_joins_the_split_answer_into_content():
    user_tool_call: Final = dict(
        id="toolu_user",
        type="function",
        function=dict(name="lookup_change_window", arguments='{"system": "ledger"}'),
        index=2,
    )
    first_field, second_field = _json_tool_calls(
        {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": _RISK_OBJECT["tier"]},
        {"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": _RISK_OBJECT["summary"]},
    )

    replacement, remaining_tool_calls, extra_content = _resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=[first_field, user_tool_call, second_field],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert replacement is None
    assert remaining_tool_calls == [user_tool_call]
    assert extra_content is not None
    assert json.loads(extra_content) == _RISK_OBJECT




class AnthropicConfig:
    """litellm's ``AnthropicConfig`` methods these tests call, as literllm's
    provider functions."""

    def map_tool_helper(self, tool):
        mapped_tool = a._map_tool(tool)
        return (None, mapped_tool) if mapped_tool.get("type") in ("url", "mcp") else (mapped_tool, None)

    def calculate_usage(self, usage_object, reasoning_content=None, completion_response=None):
        return a._usage(usage_object, reasoning_content, completion_response)

    def map_openai_params(self, non_default_params, optional_params, model, drop_params=False):
        # literllm maps at request time: carry the OpenAI params to transform_request.
        return dict(non_default_params)

    def transform_request(self, model, messages, optional_params=None, litellm_params=None, headers=None):
        return body(model, messages, **(optional_params or {}))

    def extract_response_content(self, completion_response):
        return a._extract_response_content(completion_response)

    def transform_parsed_response(
        self, completion_response, raw_response=None, model_response=None, json_mode=None, tool_name_reverse_map=None, **_
    ):
        params = {"response_format": {"type": "json_object"}} if json_mode else {}
        if tool_name_reverse_map:
            # literllm rebuilds the reverse map from the request's tools.
            params["tools"] = _tools_for_reverse_map(tool_name_reverse_map)
        return a.chat_response("claude-sonnet-4-5", completion_response, messages=[], params=params)

    def transform_response(self, model, raw_response, model_response=None, logging_obj=None, request_data=None, messages=None, optional_params=None, litellm_params=None, encoding=None, api_key=None, json_mode=None):
        params = {k: v for k, v in (optional_params or {}).items() if k in ("tools", "response_format")}
        if json_mode and "response_format" not in params:
            params["response_format"] = {"type": "json_object"}
        return a.chat_response(model, raw_response.json(), messages=messages or [], params=params)


AllMessageValues = dict


def parts_of(value):
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def message_field(message, key):
    return message.get(key) if isinstance(message, dict) else getattr(message, key, None)


def validated_object_mapping(value):
    return value if isinstance(value, dict) else None


def _tools_for_reverse_map(reverse_map):
    tools = [_fn_tool(original) for original in reverse_map.values()]
    assert a.tool_name_reverse_map("claude-opus-5-5", {"tools": tools}) == reverse_map
    return tools


def ModelResponseIterator(streaming_response, sync_stream=True, tool_name_reverse_map=None):  # noqa: N802
    stream = a.ChatStream("claude-opus-5-5", messages=[], params={"tools": _tools_for_reverse_map(tool_name_reverse_map or {})} if tool_name_reverse_map else {})
    stream.chunk_parser = stream.parse
    return stream


def anthropic_server_tool_call_params(message):
    fields = message.provider_specific_fields or {}
    return tuple(fields.get("server_tool_calls", ()))


from unittest.mock import MagicMock  # noqa: E402  stand-in raw responses; literllm never reads them

import httpx  # noqa: E402

from literllm.types import Message, ModelResponse  # noqa: E402


def _request_betas(tools, **params):
    beta = request("claude-sonnet-4-5-20250929", tools=tools, **params).headers.get("anthropic-beta", "")
    return beta.split(",") if beta else []


def test_tool_search_regex_detection():
    assert "advanced-tool-use-2025-11-20" in _request_betas([{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}])
    assert "advanced-tool-use-2025-11-20" not in _request_betas([{"type": "function", "function": {"name": "get_weather"}}])


def test_tool_search_bm25_detection():
    assert "advanced-tool-use-2025-11-20" in _request_betas([{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}])


def test_tool_search_beta_header():
    assert "advanced-tool-use-2025-11-20" in _request_betas([{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}])


def test_programmatic_tool_calling_beta_header():
    tools = [
        {"type": "code_execution_20250825", "name": "code_execution"},
        {
            "type": "function",
            "function": {"name": "query_database", "description": "Execute a SQL query", "parameters": {"type": "object", "properties": {}}},
            "allowed_callers": ["code_execution_20250825"],
        },
    ]
    assert "advanced-tool-use-2025-11-20" in _request_betas(tools)


def test_input_examples_beta_header():
    tools = [
        {
            "type": "function",
            "function": {"name": "get_weather", "description": "Get weather information", "parameters": {"type": "object", "properties": {}}},
            "input_examples": [{"location": "San Francisco, CA"}],
        }
    ]
    assert "advanced-tool-use-2025-11-20" in _request_betas(tools)


def test_anthropic_memory_tool_auto_adds_beta_header():
    req = request("claude-3-5-sonnet-20240620", [{"role": "user", "content": "Remember this."}], tools=[{"type": "memory_20250818", "name": "memory"}])
    assert req.headers["anthropic-beta"] == "context-management-2025-06-27"
def test_tool_search_regex_mapping():
    """Test that tool search regex tools are properly mapped"""
    config = AnthropicConfig()

    tool = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}

    mapped_tool, mcp_server = config.map_tool_helper(tool)

    assert mapped_tool is not None
    assert mapped_tool["type"] == "tool_search_tool_regex_20251119"
    assert mapped_tool["name"] == "tool_search_tool_regex"
    assert mcp_server is None


def test_tool_search_bm25_mapping():
    """Test that tool search BM25 tools are properly mapped"""
    config = AnthropicConfig()

    tool = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}

    mapped_tool, mcp_server = config.map_tool_helper(tool)

    assert mapped_tool is not None
    assert mapped_tool["type"] == "tool_search_tool_bm25_20251119"
    assert mapped_tool["name"] == "tool_search_tool_bm25"
    assert mcp_server is None


def test_tool_search_usage_tracking():
    """Test that tool_search_requests are tracked in usage"""
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 100,
        "output_tokens": 50,
        "server_tool_use": {"tool_search_requests": 2},
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    assert usage.server_tool_use is not None
    assert usage.server_tool_use.tool_search_requests == 2


def test_defer_loading_preserved_in_transformation():
    """Test that defer_loading parameter is preserved when transforming tools"""
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
        "defer_loading": True,
    }

    mapped_tool, mcp_server = config.map_tool_helper(tool)

    assert mapped_tool is not None
    assert mapped_tool.get("defer_loading") is True
    assert mapped_tool["name"] == "get_weather"
    assert mcp_server is None


def test_defer_loading_rejects_non_boolean_values():
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        "defer_loading": "true",
    }

    with pytest.raises(exceptions.BadRequestError, match="defer_loading must be a boolean"):
        config.map_tool_helper(tool)


def test_allowed_callers_field_preservation():
    """Test that allowed_callers field is preserved during tool transformation."""
    config = AnthropicConfig()

    # Test with top-level allowed_callers
    tool_with_allowed_callers = {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a SQL query",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
        "allowed_callers": ["code_execution_20250825"],
    }

    transformed_tool, _ = config.map_tool_helper(tool_with_allowed_callers)
    assert transformed_tool is not None
    assert "allowed_callers" in transformed_tool
    assert transformed_tool["allowed_callers"] == ["code_execution_20250825"]


def test_code_execution_20250825_tool_type():
    """Test that code_execution_20250825 tool type is handled correctly."""
    config = AnthropicConfig()

    tool = {"type": "code_execution_20250825", "name": "code_execution"}

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert transformed_tool["type"] == "code_execution_20250825"
    assert transformed_tool["name"] == "code_execution"


def test_allowed_callers_in_function_field():
    """Test that allowed_callers in function field is also preserved."""
    config = AnthropicConfig()

    # Test with function.allowed_callers
    tool = {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a SQL query",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
            "allowed_callers": ["code_execution_20250825"],
        },
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert "allowed_callers" in transformed_tool
    assert transformed_tool["allowed_callers"] == ["code_execution_20250825"]


def test_input_examples_field_preservation():
    """Test that input_examples field is preserved during tool transformation."""
    config = AnthropicConfig()

    # Test with top-level input_examples
    tool_with_examples = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        },
        "input_examples": [
            {"location": "San Francisco, CA", "unit": "fahrenheit"},
            {"location": "Tokyo, Japan", "unit": "celsius"},
        ],
    }

    transformed_tool, _ = config.map_tool_helper(tool_with_examples)
    assert transformed_tool is not None
    assert "input_examples" in transformed_tool
    assert len(transformed_tool["input_examples"]) == 2
    assert transformed_tool["input_examples"][0]["location"] == "San Francisco, CA"


def test_input_examples_in_function_field():
    """Test that input_examples in function field is also preserved."""
    config = AnthropicConfig()

    # Test with function.input_examples
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
            "input_examples": [
                {"location": "Paris, France"},
                {"location": "London, UK"},
            ],
        },
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert "input_examples" in transformed_tool
    assert len(transformed_tool["input_examples"]) == 2


def test_input_examples_with_other_features():
    """Test that input_examples works alongside other tool features."""
    config = AnthropicConfig()

    # Tool with input_examples, defer_loading, and allowed_callers
    tool = {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a SQL query",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
        "input_examples": [{"sql": "SELECT * FROM users WHERE id = 1"}],
        "defer_loading": True,
        "allowed_callers": ["code_execution_20250825"],
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert "input_examples" in transformed_tool
    assert "defer_loading" in transformed_tool
    assert "allowed_callers" in transformed_tool
    assert transformed_tool["defer_loading"] is True
    assert transformed_tool["allowed_callers"] == ["code_execution_20250825"]


def test_input_examples_empty_list_not_added():
    """Test that empty input_examples list is not added to transformed tool."""
    config = AnthropicConfig()

    # Tool with empty input_examples
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
        "input_examples": [],
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    # Empty list should not be added
    assert "input_examples" not in transformed_tool or len(transformed_tool.get("input_examples", [])) == 0


# ============ Effort Parameter Tests ============


def test_advisor_tool_map_tool_helper():
    """advisor_20260301 tool type should not raise ValueError."""
    config = AnthropicConfig()
    tool = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "claude-opus-4-6",
    }
    returned_tool, mcp_server = config.map_tool_helper(tool)  # type: ignore
    assert returned_tool is not None
    assert returned_tool["type"] == "advisor_20260301"
    assert returned_tool["model"] == "claude-opus-4-6"
    assert mcp_server is None


def test_advisor_tool_map_tool_helper_with_optional_fields():
    """advisor_20260301 tool with max_uses and caching should be mapped correctly."""
    config = AnthropicConfig()
    tool = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "claude-opus-4-6",
        "max_uses": 3,
        "caching": {"type": "ephemeral", "ttl": "5m"},
    }
    returned_tool, _ = config.map_tool_helper(tool)  # type: ignore
    assert returned_tool is not None
    assert returned_tool["max_uses"] == 3
    assert returned_tool["caching"] == {"type": "ephemeral", "ttl": "5m"}


def test_advisor_tool_map_tool_helper_missing_model():
    """advisor_20260301 without model should raise ValueError."""
    config = AnthropicConfig()
    tool = {"type": "advisor_20260301", "name": "advisor"}
    with pytest.raises(exceptions.BadRequestError, match="valid model"):
        config.map_tool_helper(tool)  # type: ignore


def test_advisor_beta_header_injected():
    assert "advisor-tool-2026-03-01" in _request_betas([{"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-4-6"}])


def test_advisor_beta_header_not_injected_without_tool():
    assert "advisor-tool-2026-03-01" not in _request_betas([_weather_tool()])

def _assert_no_unresolved_refs(input_schema: dict) -> None:
    import json

    blob = json.dumps(input_schema)
    assert "$ref" not in blob, f"unresolved $ref in transformed input_schema: {blob}"


def test_map_tool_helper_inlines_components_schemas_refs():
    """OpenAPI `components.schemas` $refs (AgentCore-style) must be inlined."""
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "slides_presentations_create",
            "description": "Create a Google Slides presentation",
            "parameters": {
                "type": "object",
                "properties": {
                    "body": {"$ref": "#/components/schemas/Presentation"},
                },
                "required": ["body"],
                "components": {
                    "schemas": {
                        "Presentation": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "presentationId": {"type": "string"},
                            },
                        }
                    }
                },
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    schema = transformed["input_schema"]
    _assert_no_unresolved_refs(schema)
    assert schema["properties"]["body"] == {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "presentationId": {"type": "string"},
        },
    }
    # The OpenAPI components block is not part of Anthropic's allow-list and
    # must not be forwarded.
    assert "components" not in schema


def test_map_tool_helper_inlines_legacy_definitions_refs():
    """Legacy draft-04 `definitions` $refs (DevRev MCP-style) must be inlined."""
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "create_thing",
            "description": "Create a thing",
            "parameters": {
                "type": "object",
                "properties": {
                    "thing": {"$ref": "#/definitions/Thing"},
                },
                "definitions": {
                    "Thing": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                    }
                },
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    schema = transformed["input_schema"]
    _assert_no_unresolved_refs(schema)
    assert schema["properties"]["thing"] == {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }
    assert "definitions" not in schema


def test_map_tool_helper_preserves_native_dollar_defs():
    """`$defs` is JSON Schema 2020-12 native; Anthropic resolves it itself.

    Re-implementation must not pop or unpack `$defs`.
    """
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "native_defs_tool",
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/A"}},
                "$defs": {"A": {"type": "string"}},
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    schema = transformed["input_schema"]
    assert schema["$defs"] == {"A": {"type": "string"}}
    assert schema["properties"]["a"] == {"$ref": "#/$defs/A"}


def test_map_tool_helper_does_not_mutate_caller_dict():
    """Caller-supplied tool dict must not be mutated by the inlining step."""
    import copy

    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "create_thing",
            "description": "Create a thing",
            "parameters": {
                "type": "object",
                "properties": {"thing": {"$ref": "#/definitions/Thing"}},
                "definitions": {
                    "Thing": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                    }
                },
            },
        },
    }
    snapshot = copy.deepcopy(tool)

    config.map_tool_helper(tool)

    assert tool == snapshot, "caller's tool dict was mutated in place"


def test_map_tool_helper_collision_prefers_definitions_over_components_schemas():
    """If both `definitions.X` and `components.schemas.X` exist with the same
    name, prefer the `definitions` body. ``unpack_defs`` keys refs by last path
    segment so only one body can win; pick the JSON-Schema-native one.

    This locks in the residual limitation as a deliberate contract: a ref
    written as ``#/components/schemas/X`` will *also* resolve to the
    ``definitions`` body when both namespaces define ``X``. Cross-namespace
    disambiguation would require teaching ``unpack_defs`` to key by full ref
    path, which is out of scope here.
    """
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "collision_tool",
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_definitions": {"$ref": "#/definitions/Thing"},
                    "from_components": {"$ref": "#/components/schemas/Thing"},
                },
                "definitions": {
                    "Thing": {"type": "string", "description": "from-definitions"},
                },
                "components": {
                    "schemas": {
                        "Thing": {"type": "integer", "description": "from-components"},
                    }
                },
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    expected = {"type": "string", "description": "from-definitions"}
    # Direct ref resolves to the `definitions` body (the documented winner).
    assert transformed["input_schema"]["properties"]["from_definitions"] == expected
    # Cross-namespace ref *also* resolves to the `definitions` body because
    # ``unpack_defs`` keys by last path segment -- documented limitation.
    assert transformed["input_schema"]["properties"]["from_components"] == expected


def test_eager_input_streaming_not_set_on_computer_use_tool():
    computer_tool = {
        "type": "computer_20250124",
        "function": {"name": "computer", "parameters": {"display_width_px": 1024, "display_height_px": 768}},
        "eager_input_streaming": True,
    }

    mapped_tool, _ = AnthropicConfig().map_tool_helper(computer_tool)

    assert mapped_tool["type"] == "computer_20250124"
    assert "eager_input_streaming" not in mapped_tool


def _computer_tool_with_defer_loading_and_allowed_callers(tool_type: str) -> dict[str, object]:
    return {
        "type": tool_type,
        "function": {"name": "computer", "parameters": {"display_width_px": 1024, "display_height_px": 768}},
        "defer_loading": True,
        "allowed_callers": ["code_execution_20250825"],
    }


@pytest.mark.parametrize("tool_type", ["computer_20241022", "computer_20250124"])
def test_legacy_computer_tools_drop_defer_loading_and_allowed_callers(tool_type: str):
    mapped_tool, _ = AnthropicConfig().map_tool_helper(_computer_tool_with_defer_loading_and_allowed_callers(tool_type))

    assert mapped_tool["type"] == tool_type
    assert "defer_loading" not in mapped_tool
    assert "allowed_callers" not in mapped_tool


def test_computer_20251124_keeps_defer_loading_and_allowed_callers():
    mapped_tool, _ = AnthropicConfig().map_tool_helper(
        _computer_tool_with_defer_loading_and_allowed_callers("computer_20251124")
    )

    assert mapped_tool["type"] == "computer_20251124"
    assert mapped_tool["defer_loading"] is True
    assert mapped_tool["allowed_callers"] == ["code_execution_20250825"]






def test_eager_input_streaming_reaches_anthropic_request_tools():
    result = mapped("claude-sonnet-5", tools=[_eager_chat_tool(eager_input_streaming=True)], stream=True)
    assert result["tools"][0]["eager_input_streaming"] is True
    assert result["tools"][0]["name"] == "write_file"


def test_namespace_tool_flat_nested_tools_are_extracted():
    tools = [
        {
            "type": "namespace",
            "name": "multi_agent_v1",
            "tools": [
                {
                    "type": "function",
                    "name": "close_agent",
                    "description": "Close an agent.",
                    "strict": False,
                    "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"], "additionalProperties": False},
                }
            ],
        }
    ]
    anthropic_tools, _ = a._map_tools(tools)
    assert len(anthropic_tools) == 1
    assert anthropic_tools[0]["name"] == "close_agent"


def test_namespace_tool_nested_tools_are_extracted():
    tools = [
        {
            "type": "namespace",
            "name": "multi_agent_v1",
            "description": "Tools for spawning and managing sub-agents.",
            "tools": [
                {"name": "close_agent", "type": "custom", "description": "Close an agent.", "input_schema": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}},
                {"name": "resume_agent", "type": "custom", "description": "Resume a closed agent.", "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
            ],
        },
        {
            "type": "function",
            "function": {"name": "exec_command", "description": "Run a command.", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
        },
    ]
    anthropic_tools, mcp_servers = a._map_tools(tools)
    names = [t["name"] for t in anthropic_tools]
    assert "close_agent" in names
    assert "resume_agent" in names
    assert "exec_command" in names
    assert "multi_agent_v1" not in names
    assert len(anthropic_tools) == 3
    assert mcp_servers == []


_HOSTED_MCP_TOOL = {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp", "require_approval": "never"}
_WEATHER_FUNCTION_TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}


def test_routes_with_the_mcp_connector_send_a_hosted_mcp_tool_as_an_mcp_server():
    # The AnthropicConfig row; Azure and Bedrock routes are out of scope (D1).
    result = mapped("claude-haiku-5-5", tools=[_WEATHER_FUNCTION_TOOL, _HOSTED_MCP_TOOL])
    assert [server["url"] for server in result["mcp_servers"]] == [_HOSTED_MCP_TOOL["server_url"]]
    assert [tool["name"] for tool in result["tools"]] == ["get_weather"]


BILLING_HEADER_BLOCK = {"type": "text", "text": "x-anthropic-billing-header: cc_version=1.0.abc; cc_entrypoint=cli; cch=00000;"}


def test_translate_system_message_keeps_billing_header_for_first_party_anthropic():
    system, _ = a._convert_messages(
        "claude-sonnet-4-5",
        [
            {"role": "system", "content": [BILLING_HEADER_BLOCK, {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."}]},
            {"role": "user", "content": "hi"},
        ],
    )
    texts = [block["text"] for block in system]
    assert any(t.startswith("x-anthropic-billing-header:") for t in texts)
    assert "You are Claude Code, Anthropic's official CLI for Claude." in texts


def _anthropic_message_body(content, stop_reason):
    return {
        "id": "msg_01XrAv7gc5tQNDuoADra7vB4",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 610, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 51},
    }


def test_completion_forwards_caller_anthropic_beta_header_with_computer_tool(wire):
    wire.reply(json=_anthropic_message_body([{"type": "text", "text": "Paris"}], "end_turn"))
    result = literllm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="test-key",
        api_base=wire.url,
        extra_headers={"anthropic-beta": "computer-use-2025-01-24"},
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        tools=[
            {
                "type": "computer_20241022",
                "function": {"name": "get_current_weather", "parameters": {"display_height_px": 100, "display_width_px": 100, "display_number": 1}},
            }
        ],
    )
    assert result.choices[0].message.content == "Paris"
    assert len(wire.requests) == 1
    sent = frozenset(b.strip() for b in wire.requests[0].headers["anthropic-beta"].split(","))
    assert sent == frozenset({"computer-use-2024-10-22", "computer-use-2025-01-24"})
    assert wire.requests[0].json()["tools"] == [
        {"type": "computer_20241022", "name": "get_current_weather", "display_width_px": 100, "display_height_px": 100, "display_number": 1}
    ]


def _computer_completion(wire, tool_type):
    wire.reply(json=_anthropic_message_body([{"type": "text", "text": "hi"}], "end_turn"))
    literllm.completion(
        model="anthropic/claude-opus-5",
        api_key="test-key",
        api_base=wire.url,
        messages=[{"role": "user", "content": "Say hi"}],
        tools=[{"type": tool_type, "function": {"name": "computer", "parameters": {"display_height_px": 768, "display_width_px": 1024}}}],
    )
    return wire.requests[-1].headers


@pytest.mark.parametrize(
    ("tool_type", "expected_beta"),
    [("computer_20241022", "computer-use-2024-10-22"), ("computer_20250124", "computer-use-2025-01-24"), ("computer_20251124", "computer-use-2025-11-24")],
)
def test_completion_adds_the_beta_matching_the_computer_tool_version(wire, tool_type, expected_beta):
    headers = _computer_completion(wire, tool_type)
    assert frozenset(b.strip() for b in headers["anthropic-beta"].split(",")) == frozenset({expected_beta})


def test_completion_sends_no_computer_use_beta_for_an_unknown_computer_tool_version(wire):
    assert "anthropic-beta" not in _computer_completion(wire, "computer_20991231")
def test_calculate_usage_captures_service_tier():
    """
    Anthropic returns the assigned service tier on the response usage object
    (e.g. ``"priority"``). It must be surfaced on the Usage object so it is
    visible in logs and used to select tier-specific pricing.
    """
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 410,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 585,
        "service_tier": "priority",
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    assert usage.service_tier == "priority"


def test_calculate_usage_service_tier_defaults_to_none():
    """A response without a service tier must not invent one."""
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={"input_tokens": 10, "output_tokens": 5},
        reasoning_content=None,
    )

    assert usage.service_tier is None


def test_calculate_usage_sums_compaction_and_message_iterations():
    usage: Final = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 100,
            "output_tokens": 50,
            "iterations": [
                {"iteration": 1, "type": "compaction", "input_tokens": 1000, "output_tokens": 500},
                {"iteration": 2, "type": "message", "input_tokens": 100, "output_tokens": 50},
            ],
        },
        reasoning_content=None,
    )
    assert usage.prompt_tokens == 1100
    assert usage.completion_tokens == 550
    assert usage.total_tokens == 1650
    assert usage.prompt_tokens_details.text_tokens == 1100
    assert usage.iterations is not None
    assert len(usage.iterations) == 2
    assert usage.iterations[0]["type"] == "compaction"


@pytest.mark.parametrize(
    "json_mode, tool_calls, expect_null_response",
    [
        (
            True,
            [
                {
                    "id": "toolu_013JszbnYBVygTxh6EGHEHia",
                    "type": "function",
                    "function": {
                        "name": "get_current_weather",
                        "arguments": '{"location": "New York, NY"}',
                    },
                    "index": 0,
                }
            ],
            True,
        ),
        (
            True,
            [
                {
                    "id": "toolu_013JszbnYBVygTxh6EGHEHia",
                    "type": "function",
                    "function": {
                        "name": RESPONSE_FORMAT_TOOL_NAME,
                        "arguments": '{"location": "New York, NY"}',
                    },
                    "index": 0,
                }
            ],
            False,
        ),
        (
            False,
            [
                {
                    "id": "toolu_013JszbnYBVygTxh6EGHEHia",
                    "type": "function",
                    "function": {
                        "name": RESPONSE_FORMAT_TOOL_NAME,
                        "arguments": '{"location": "New York, NY"}',
                    },
                    "index": 0,
                }
            ],
            True,
        ),
    ],
)
def test_anthropic_json_mode_and_tool_call_response(json_mode, tool_calls, expect_null_response):
    # json_mode=False: litellm leaves the calls alone, so no replacement.
    result = _resolve_json_mode_non_streaming(True, tool_calls)[0] if json_mode else None
    assert (result is None) if expect_null_response else (result is not None)


@pytest.mark.parametrize(
    "computer_tool_used, prompt_caching_set, expected_beta_header",
    [("computer_20250124", False, True), (None, True, False), ("computer_20250124", True, True), (None, False, False)],
)
def test_anthropic_beta_header(computer_tool_used, prompt_caching_set, expected_beta_header):
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi", **({"cache_control": {"type": "ephemeral"}} if prompt_caching_set else {})}]}]
    tools = [{"type": computer_tool_used, "function": {"name": "computer", "parameters": {"display_width_px": 1024, "display_height_px": 768}}}] if computer_tool_used else None
    params = {"tools": tools} if tools else {}
    headers = request("claude-sonnet-4-5-20250929", messages, **params).headers
    assert ("anthropic-beta" in headers) is expected_beta_header


def test_completion_with_required_tool_choice_and_response_format_returns_tool_calls(wire):
    # litellm turns the pydantic class into this json_schema response_format.
    wire.reply(
        json=_anthropic_message_body([{"type": "tool_use", "id": "toolu_weather", "name": "get_current_weather", "input": {"location": "NYC"}}], "tool_use")
    )
    weather_parameters = {
        "type": "object",
        "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["location"],
    }
    answer_schema = {
        "properties": {"question": {"title": "Question", "type": "string"}, "answer": {"title": "Answer", "type": "string"}},
        "required": ["question", "answer"],
        "title": "WeatherAnswer",
        "type": "object",
        "additionalProperties": False,
    }
    result = literllm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="test-key",
        api_base=wire.url,
        messages=[
            {"role": "system", "content": "response user question with JSON object"},
            {"role": "user", "content": "Hey! What's the weather in NewYork?"},
        ],
        tool_choice="required",
        response_format={"type": "json_schema", "json_schema": {"name": "WeatherAnswer", "schema": answer_schema, "strict": True}},
        tools=[{"type": "function", "function": {"name": "get_current_weather", "description": "Get the current weather in a given location", "parameters": weather_parameters}}],
    )
    request_body = wire.requests[-1].json()
    assert request_body["tool_choice"] == {"type": "any"}
    assert request_body["tools"] == [
        {"name": "get_current_weather", "input_schema": weather_parameters, "type": "custom", "description": "Get the current weather in a given location"}
    ]
    assert request_body["output_format"] == {"type": "json_schema", "schema": answer_schema}
    assert result.choices[0].finish_reason == "tool_calls"
    assert [tc.model_dump() for tc in result.choices[0].message.tool_calls] == [
        {"index": 0, "function": {"arguments": '{"location": "NYC"}', "name": "get_current_weather"}, "id": "toolu_weather", "type": "function"}
    ]


def test_anthropic_beta_header_merging_with_output_format():
    req = request(
        "claude-sonnet-4-5-20250929",
        extra_headers={"anthropic-beta": "context-1m-2025-08-07"},
        response_format=_rf({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}),
    )
    beta_value = req.headers["anthropic-beta"]
    assert "context-1m-2025-08-07" in beta_value
    assert "structured-outputs-2025-11-13" in beta_value
def test_extract_response_content_with_citations():
    config = AnthropicConfig()

    completion_response = {
        "id": "msg_01XrAv7gc5tQNDuoADra7vB4",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "According to the documents, "},
            {
                "citations": [
                    {
                        "type": "char_location",
                        "cited_text": "The grass is green. ",
                        "document_index": 0,
                        "document_title": "My Document",
                        "start_char_index": 0,
                        "end_char_index": 20,
                    }
                ],
                "type": "text",
                "text": "the grass is green",
            },
            {"type": "text", "text": " and "},
            {
                "citations": [
                    {
                        "type": "char_location",
                        "cited_text": "The sky is blue.",
                        "document_index": 0,
                        "document_title": "My Document",
                        "start_char_index": 20,
                        "end_char_index": 36,
                    }
                ],
                "type": "text",
                "text": "the sky is blue",
            },
            {"type": "text", "text": "."},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 610,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 51,
        },
    }

    _, citations, _, _, _, _, _, _ = config.extract_response_content(completion_response)
    assert citations == [
        [
            {
                "type": "char_location",
                "cited_text": "The grass is green. ",
                "document_index": 0,
                "document_title": "My Document",
                "start_char_index": 0,
                "end_char_index": 20,
                "supported_text": "the grass is green",
            },
        ],
        [
            {
                "type": "char_location",
                "cited_text": "The sky is blue.",
                "document_index": 0,
                "document_title": "My Document",
                "start_char_index": 20,
                "end_char_index": 36,
                "supported_text": "the sky is blue",
            },
        ],
    ]


def test_web_search_tool_result_extraction():
    """
    Test that web_search_tool_result blocks are correctly extracted and preserved.

    Fixes: https://github.com/BerriAI/litellm/issues/17737
    - web_search_tool_result was being dropped entirely from the response
    - This caused multi-turn conversations to fail because the web search results
      were not available for reconstruction
    """
    config = AnthropicConfig()

    # Simulating actual Anthropic API response with web search
    completion_response = {
        "id": "msg_web_search_test",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "web_search",
                "input": {"query": "average weight african elephant kg"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com/elephants",
                        "title": "African Elephant Facts",
                        "encrypted_content": "encrypted_data_here",
                        "page_age": "2024-01-15",
                        "snippet": "Adult African elephants weigh between 4,000-6,000 kg...",
                    }
                ],
            },
            {
                "type": "text",
                "text": "Based on my search, African elephants weigh around 5,000 kg.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01XYZ789",
                "name": "add_numbers",
                "input": {"a": 5000, "b": 100},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "server_tool_use": {"web_search_requests": 1},
        },
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify text extraction
    assert "Based on my search" in text
    assert "5,000 kg" in text

    # Verify tool calls (should have both server_tool_use and tool_use)
    assert len(tool_calls) == 2
    assert tool_calls[0]["id"] == "srvtoolu_01ABC123"
    assert tool_calls[0]["function"]["name"] == "web_search"
    assert tool_calls[1]["id"] == "toolu_01XYZ789"
    assert tool_calls[1]["function"]["name"] == "add_numbers"

    # Verify web_search_results is extracted (THIS WAS THE BUG - it was None before the fix)
    assert web_search_results is not None
    assert len(web_search_results) == 1
    assert web_search_results[0]["type"] == "web_search_tool_result"
    assert web_search_results[0]["tool_use_id"] == "srvtoolu_01ABC123"
    assert len(web_search_results[0]["content"]) == 1
    assert web_search_results[0]["content"][0]["url"] == "https://example.com/elephants"
    assert web_search_results[0]["content"][0]["title"] == "African Elephant Facts"


def test_web_search_tool_result_in_provider_specific_fields():
    """
    Test that web_search_results is included in provider_specific_fields.

    This ensures users can access the web search results via:
    response.choices[0].message.provider_specific_fields["web_search_results"]
    """
    import httpx


    config = AnthropicConfig()

    completion_response = {
        "id": "msg_web_search_provider_fields",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_provider_test",
                "name": "web_search",
                "input": {"query": "test query"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_provider_test",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com/test",
                        "title": "Test Result",
                        "snippet": "Test snippet content",
                    }
                ],
            },
            {"type": "text", "text": "Here is the result."},
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 50,
            "output_tokens": 25,
            "server_tool_use": {"web_search_requests": 1},
        },
    }

    raw_response = httpx.Response(status_code=200, headers={})
    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify web_search_results is in provider_specific_fields
    provider_fields = result.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    assert "web_search_results" in provider_fields
    assert len(provider_fields["web_search_results"]) == 1
    assert provider_fields["web_search_results"][0]["type"] == "web_search_tool_result"
    assert provider_fields["web_search_results"][0]["tool_use_id"] == "srvtoolu_provider_test"


def test_multiple_web_search_tool_results():
    """
    Test that multiple web_search_tool_result blocks are all extracted.
    """
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_search1",
                "name": "web_search",
                "input": {"query": "african elephant weight"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_search1",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example1.com",
                        "title": "Result 1",
                        "snippet": "First result",
                    }
                ],
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_search2",
                "name": "web_search",
                "input": {"query": "asian elephant weight"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_search2",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example2.com",
                        "title": "Result 2",
                        "snippet": "Second result",
                    }
                ],
            },
            {"type": "text", "text": "Found information about both elephants."},
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify both web_search_tool_results are extracted
    assert web_search_results is not None
    assert len(web_search_results) == 2
    assert web_search_results[0]["tool_use_id"] == "srvtoolu_search1"
    assert web_search_results[1]["tool_use_id"] == "srvtoolu_search2"


def test_code_execution_tool_results_extraction():
    """
    Test that code execution tool results (bash_code_execution_tool_result,
    text_editor_code_execution_tool_result) are properly extracted and exposed
    in provider_specific_fields.

    Related to: https://github.com/BerriAI/litellm/issues/xxxxx
    """
    import httpx


    config = AnthropicConfig()

    # Mock Anthropic response with code execution tool results
    mock_anthropic_response = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "I'll calculate that for you."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC",
                "name": "bash_code_execution",
                "input": {"command": "python3 << 'EOF'\nprint(2 + 2)\nEOF\n"},
            },
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01ABC",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "4\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01DEF",
                "name": "text_editor_code_execution",
                "input": {
                    "command": "create",
                    "path": "test.txt",
                    "file_text": "Hello",
                },
            },
            {
                "type": "text_editor_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01DEF",
                "content": {
                    "type": "text_editor_code_execution_result",
                    "is_file_update": False,
                },
            },
            {"type": "text", "text": "Done!"},
        ],
        "stop_reason": "stop",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    # Create mock HTTP response
    mock_raw_response = MagicMock(spec=httpx.Response)
    mock_raw_response.json.return_value = mock_anthropic_response
    mock_raw_response.status_code = 200
    mock_raw_response.headers = {}

    model_response = ModelResponse()

    transformed_response = config.transform_parsed_response(
        completion_response=mock_anthropic_response,
        raw_response=mock_raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    assert transformed_response.choices[0].message.tool_calls is None

    provider_fields = transformed_response.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    server_tool_calls: Final = anthropic_server_tool_call_params(transformed_response.choices[0].message)
    assert [(call["id"], call["function"].get("name")) for call in server_tool_calls] == [
        ("srvtoolu_01ABC", "bash_code_execution"),
        ("srvtoolu_01DEF", "text_editor_code_execution"),
    ]

    # Verify tool results are in provider_specific_fields
    assert "tool_results" in provider_fields
    assert provider_fields["tool_results"] is not None
    assert len(provider_fields["tool_results"]) == 2

    # Verify bash_code_execution_tool_result
    bash_result = provider_fields["tool_results"][0]
    assert bash_result["type"] == "bash_code_execution_tool_result"
    assert bash_result["tool_use_id"] == "srvtoolu_01ABC"
    assert bash_result["content"]["stdout"] == "4\n"
    assert bash_result["content"]["return_code"] == 0

    # Verify text_editor_code_execution_tool_result
    editor_result = provider_fields["tool_results"][1]
    assert editor_result["type"] == "text_editor_code_execution_tool_result"
    assert editor_result["tool_use_id"] == "srvtoolu_01DEF"
    assert editor_result["content"]["is_file_update"] is False

    # Verify text content is properly concatenated
    assert "I'll calculate that for you." in transformed_response.choices[0].message.content
    assert "Done!" in transformed_response.choices[0].message.content


def test_server_and_client_tool_calls_split_by_block_type_not_id_prefix():
    completion_response: Final = {
        "id": "msg_split",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "server_tool_use", "id": "toolu_server", "name": "web_search", "input": {"query": "persimmon"}},
            {"type": "tool_use", "id": "srvtoolu_client", "name": "get_weather", "input": {"city": "Paris"}},
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    raw_response: Final = MagicMock(spec=httpx.Response)
    raw_response.headers = {}

    message: Final = (
        AnthropicConfig()
        .transform_parsed_response(
            completion_response=completion_response,
            raw_response=raw_response,
            model_response=ModelResponse(),
            json_mode=False,
            prefix_prompt=None,
        )
        .choices[0]
        .message
    )

    assert [
        (call["id"], call["function"].get("name"), call["function"].get("arguments"))
        for call in anthropic_server_tool_call_params(message)
    ] == [("toolu_server", "web_search", '{"query": "persimmon"}')]
    assert [
        (tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in message.tool_calls or ()
    ] == [("srvtoolu_client", "get_weather", '{"city": "Paris"}')]


def test_code_execution_tool_results_in_hidden_params():
    """
    Test that tool_results reaches _hidden_params so the Responses API adapter
    can surface them via provider_specific_fields.

    The Responses API adapter reads _hidden_params.get("provider_specific_fields")
    to set provider_specific_fields on the response. Without this, server-side
    code execution results (stdout/stderr) are lost when using responses.create().
    """
    import httpx


    config = AnthropicConfig()

    mock_anthropic_response = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "Here's the result."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC",
                "name": "bash_code_execution",
                "input": {"command": "echo hello"},
            },
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01ABC",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "hello\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        ],
        "stop_reason": "stop",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    mock_raw_response = MagicMock(spec=httpx.Response)
    mock_raw_response.json.return_value = mock_anthropic_response
    mock_raw_response.status_code = 200
    mock_raw_response.headers = {}

    model_response = ModelResponse()

    transformed_response = config.transform_parsed_response(
        completion_response=mock_anthropic_response,
        raw_response=mock_raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify tool_results is in _hidden_params for the Responses API adapter
    hidden = transformed_response._hidden_params
    assert "provider_specific_fields" in hidden
    assert "tool_results" in hidden["provider_specific_fields"]
    assert len(hidden["provider_specific_fields"]["tool_results"]) == 1
    assert hidden["provider_specific_fields"]["tool_results"][0]["content"]["stdout"] == "hello\n"


def _tool_search_turn(tool_references: list[str], last_block: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_01Search",
            "name": "tool_search_tool_bm25",
            "input": {"query": "weather"},
        },
        {
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_01Search",
            "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [{"type": "tool_reference", "tool_name": name} for name in tool_references],
            },
        },
        last_block,
    ]




# litellm tests/unit/llms/anthropic/anthropic_docs_refusal.py, copied verbatim from
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#refusal-response
ANTHROPIC_DOCS_REFUSAL_MESSAGE = {
    "id": "msg_01XFUDYJgAACzvnptvVoYEL",
    "type": "message",
    "role": "assistant",
    "model": "claude-fable-5",
    "content": [],
    "stop_reason": "refusal",
    "stop_details": {
        "type": "refusal",
        "category": "cyber",
        "explanation": "This request was declined because it could enable cyber harm.",
    },
    "usage": {"input_tokens": 412, "output_tokens": 0},
}
def test_web_search_tool_result_backwards_compatibility():
    """
    Test that web_search_tool_result continues to be stored in web_search_results
    for backwards compatibility, not in tool_results.
    """
    import httpx


    config = AnthropicConfig()

    mock_anthropic_response = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "Here are the results."},
            {
                "type": "web_search_tool_result",
                "search_query": "test query",
                "results": [{"title": "Result 1", "url": "https://example.com"}],
            },
        ],
        "stop_reason": "stop",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    mock_raw_response = MagicMock(spec=httpx.Response)
    mock_raw_response.json.return_value = mock_anthropic_response
    mock_raw_response.status_code = 200
    mock_raw_response.headers = {}

    model_response = ModelResponse()

    transformed_response = config.transform_parsed_response(
        completion_response=mock_anthropic_response,
        raw_response=mock_raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify web_search_tool_result is in web_search_results (not tool_results)
    provider_fields = transformed_response.choices[0].message.provider_specific_fields
    assert "web_search_results" in provider_fields
    assert provider_fields["web_search_results"] is not None
    assert len(provider_fields["web_search_results"]) == 1
    assert provider_fields["web_search_results"][0]["type"] == "web_search_tool_result"

    # Should NOT be in tool_results
    assert provider_fields.get("tool_results") is None


# ============ Compaction Tests ============


def test_compaction_block_extraction():
    """
    Test that compaction blocks are correctly extracted from Anthropic response.
    """
    config = AnthropicConfig()

    completion_response = {
        "id": "msg_compaction_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-6",
        "content": [
            {
                "type": "compaction",
                "content": "Summary of the conversation: The user requested help building a web scraper...",
            },
            {
                "type": "text",
                "text": "I don't have access to real-time data, so I can't provide the current weather in San Francisco.",
            },
        ],
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "usage": {"input_tokens": 86, "output_tokens": 100},
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify compaction blocks are extracted
    assert compaction_blocks is not None
    assert len(compaction_blocks) == 1
    assert compaction_blocks[0]["type"] == "compaction"
    assert "Summary of the conversation" in compaction_blocks[0]["content"]

    # Verify text content is extracted
    assert "I don't have access to real-time data" in text


def test_compaction_block_in_provider_specific_fields():
    """
    Test that compaction blocks are included in provider_specific_fields.
    """
    import httpx


    config = AnthropicConfig()

    completion_response = {
        "id": "msg_compaction_provider_fields",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-6",
        "content": [
            {
                "type": "compaction",
                "content": "Summary of the conversation: The user requested help building a web scraper...",
            },
            {"type": "text", "text": "Here is the response."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 50, "output_tokens": 25},
    }

    raw_response = httpx.Response(status_code=200, headers={})
    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify compaction_blocks is in provider_specific_fields
    provider_fields = result.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    assert "compaction_blocks" in provider_fields
    assert len(provider_fields["compaction_blocks"]) == 1
    assert provider_fields["compaction_blocks"][0]["type"] == "compaction"
    assert "Summary of the conversation" in provider_fields["compaction_blocks"][0]["content"]


def test_multiple_compaction_blocks():
    """
    Test that multiple compaction blocks are all extracted.
    """
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {"type": "compaction", "content": "First summary..."},
            {"type": "text", "text": "Some text."},
            {"type": "compaction", "content": "Second summary..."},
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify both compaction blocks are extracted
    assert compaction_blocks is not None
    assert len(compaction_blocks) == 2
    assert compaction_blocks[0]["content"] == "First summary..."
    assert compaction_blocks[1]["content"] == "Second summary..."


def _refusal_message_body(stop_reason: str, stop_details: dict | None) -> dict:
    return {**ANTHROPIC_DOCS_REFUSAL_MESSAGE, "stop_reason": stop_reason, "stop_details": stop_details}


def _transform_message_body(body: dict) -> ModelResponse:
    return AnthropicConfig().transform_parsed_response(
        completion_response=body,
        raw_response=httpx.Response(status_code=200, headers={}),
        model_response=ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )


def test_refusal_stop_details_kept_in_provider_specific_fields():
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    result: Final = _transform_message_body(ANTHROPIC_DOCS_REFUSAL_MESSAGE)

    assert result.choices[0].finish_reason == "content_filter"
    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert provider_fields["stop_details"] == stop_details
    assert result._hidden_params["provider_specific_fields"]["stop_details"] == stop_details


def test_refusal_without_stop_details_keeps_the_native_stop_reason():
    result: Final = _transform_message_body(_refusal_message_body("refusal", None))

    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert "stop_details" not in provider_fields


def test_end_turn_response_carries_no_stop_details():
    result: Final = _transform_message_body(_refusal_message_body("end_turn", None))

    assert result.choices[0].finish_reason == "stop"
    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert "stop_details" not in provider_fields
    assert "stop_reason" not in provider_fields


def test_refusal_explanation_reaches_the_client_as_the_message_refusal():
    result: Final = _transform_message_body(ANTHROPIC_DOCS_REFUSAL_MESSAGE)

    assert result.choices[0].message.refusal == ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]["explanation"]


@pytest.mark.parametrize(
    "stop_details",
    [None, {"type": "refusal", "category": "cyber", "explanation": None}, {"type": "refusal", "explanation": ""}],
    ids=["no_stop_details", "null_explanation", "empty_explanation"],
)
def test_refusal_without_an_explanation_sets_no_message_refusal(stop_details: dict | None):
    result: Final = _transform_message_body(_refusal_message_body("refusal", stop_details))

    assert result.choices[0].message.get("refusal") is None


_RAN_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_ran",
    "name": "web_search",
    "input": {"query": "tokyo"},
}
_RAN_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_ran",
    "content": [
        {"type": "web_search_result", "url": "https://tokyo.example", "title": "Tokyo", "encrypted_content": "e"}
    ],
}
_PENDING_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_pending",
    "name": "web_search",
    "input": {"query": "next city"},
}


def _paused_turn(*content: dict) -> dict:
    return {**_refusal_message_body("pause_turn", None), "content": list(content)}


def test_pause_turn_is_an_unfinished_turn_that_keeps_its_native_stop_reason():
    result: Final = _transform_message_body(_paused_turn(_RAN_SEARCH, _RAN_SEARCH_RESULT, _PENDING_SEARCH))

    assert result.choices[0].finish_reason == "length"
    assert result.choices[0].message.provider_specific_fields["stop_reason"] == "pause_turn"


@pytest.mark.parametrize(
    ("content", "expected_calls"),
    [
        (
            (_RAN_SEARCH, _RAN_SEARCH_RESULT, _PENDING_SEARCH),
            [("ws_srvtoolu_ran", "completed", "tokyo"), ("ws_srvtoolu_pending", "in_progress", "next city")],
        ),
        ((_PENDING_SEARCH,), [("ws_srvtoolu_pending", "in_progress", "next city")]),
    ],
    ids=["after_a_finished_search", "before_any_search_result"],
)
def test_pause_turn_lists_the_search_it_has_not_run_yet_as_in_progress(
    content: tuple[dict, ...], expected_calls: list[tuple[str, str, str]]
):
    result: Final = _transform_message_body(_paused_turn(*content))

    calls: Final = result.choices[0].message.provider_specific_fields["web_search_calls"]
    assert [(call.id, call.status, call.action.query) for call in calls] == expected_calls


def _json_mode_message_body(stop_reason: str, stop_details: dict | None) -> dict:
    return {
        **_refusal_message_body(stop_reason, stop_details),
        "content": [
            {"type": "tool_use", "id": "toolu_json", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {"answer": "Hello"}}
        ],
    }


def _transform_json_mode_body(body: dict) -> ModelResponse:
    return AnthropicConfig().transform_parsed_response(
        completion_response=body,
        raw_response=httpx.Response(status_code=200, headers={}),
        model_response=ModelResponse(),
        json_mode=True,
        prefix_prompt=None,
    )


def test_json_mode_refusal_keeps_stop_details_on_the_message():
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    result: Final = _transform_json_mode_body(_json_mode_message_body("refusal", stop_details))

    message: Final = result.choices[0].message
    assert json.loads(message.content) == {"answer": "Hello"}
    assert message.provider_specific_fields == {"stop_reason": "refusal", "stop_details": stop_details}
    assert message.refusal == stop_details["explanation"]


def test_json_mode_tool_use_turn_adds_no_stop_fields_to_the_message():
    result: Final = _transform_json_mode_body(_json_mode_message_body("tool_use", None))

    message: Final = result.choices[0].message
    assert json.loads(message.content) == {"answer": "Hello"}
    assert not message.provider_specific_fields


def test_json_mode_keeps_the_thinking_that_preceded_the_json_tool_call():
    thinking_block: Final = {"type": "thinking", "thinking": "The user wants a greeting.", "signature": "sig-1"}
    body: Final = _json_mode_message_body("tool_use", None)
    result: Final = _transform_json_mode_body({**body, "content": [thinking_block, *body["content"]]})

    message: Final = result.choices[0].message
    assert json.loads(message.content) == {"answer": "Hello"}
    assert message.reasoning_content == thinking_block["thinking"]
    assert [block["signature"] for block in message.thinking_blocks] == [thinking_block["signature"]]


def test_non_dict_upstream_body_still_transforms_without_refusal_fields() -> None:
    result = AnthropicConfig().transform_parsed_response(
        completion_response=MagicMock(),
        raw_response=httpx.Response(200, headers={}),
        model_response=ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )
    provider_specific_fields = result.choices[0].message.provider_specific_fields or {}
    assert "stop_details" not in provider_specific_fields


_INPUT_TRANSFORMATIONS: Final = [{"type": "thinking_block_binding", "count": 2}]


def _input_transformations_response() :
    return dict(
        id="msg_input_transformations",
        type="message",
        role="assistant",
        model="claude-sonnet-4-6",
        content=[{"type": "text", "text": "ok"}],
        stop_reason="end_turn",
        stop_sequence=None,
        usage={"input_tokens": 12, "output_tokens": 3},
        input_transformations=_INPUT_TRANSFORMATIONS,
    )


def test_chat_response_surfaces_input_transformations_in_provider_specific_fields() -> None:
    result: Final = AnthropicConfig().transform_response(
        model="claude-sonnet-4-6",
        raw_response=httpx.Response(200, json=_input_transformations_response()),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.choices[0].message.provider_specific_fields["input_transformations"] == _INPUT_TRANSFORMATIONS


def test_chat_response_without_input_transformations_adds_no_key() -> None:
    completion_response: Final = {
        key: value for key, value in _input_transformations_response().items() if key != "input_transformations"
    }
    result: Final = AnthropicConfig().transform_response(
        model="claude-sonnet-4-6",
        raw_response=httpx.Response(200, json=completion_response),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert "input_transformations" not in result.choices[0].message.provider_specific_fields


def test_json_mode_chat_response_keeps_input_transformations() -> None:
    completion_response: Final = {
        **_input_transformations_response(),
        "content": [
            {"type": "tool_use", "id": "toolu_json", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {"answer": 42}}
        ],
        "stop_reason": "tool_use",
    }
    result: Final = AnthropicConfig().transform_response(
        model="claude-sonnet-4-6",
        raw_response=httpx.Response(200, json=completion_response),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
        json_mode=True,
    )

    assert json.loads(result.choices[0].message.content) == {"answer": 42}
    assert result.choices[0].message.provider_specific_fields["input_transformations"] == _INPUT_TRANSFORMATIONS




def test_streaming_iterator_reverse_maps_tool_use_name():
    stream = a.ChatStream("claude-sonnet-4", messages=[], params={"tools": [_fn_tool(BAD)]})
    chunk = {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": GOOD, "input": {}}}
    tool_calls = stream.parse(chunk).choices[0].delta.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == BAD


def test_streaming_iterator_passthrough_when_name_not_in_map():
    stream = a.ChatStream("claude-sonnet-4", messages=[], params={})
    chunk = {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "plain_tool", "input": {}}}
    tool_calls = stream.parse(chunk).choices[0].delta.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "plain_tool"
def test_server_tool_use_in_response():
    """Test that server_tool_use blocks are parsed correctly"""
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "tool_search_tool_regex",
                "input": {"query": "weather"},
            }
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    assert len(tool_calls) == 1
    assert tool_calls[0]["id"] == "srvtoolu_01ABC123"
    assert tool_calls[0]["function"]["name"] == "tool_search_tool_regex"
    assert web_search_results is None


def test_tool_search_complete_response_parsing():
    """Test parsing a complete tool search response with server_tool_use and tool_search_tool_result blocks"""
    config = AnthropicConfig()

    # Simulating actual Anthropic API response with tool search
    completion_response = {
        "content": [
            {
                "type": "text",
                "text": "I'll search for weather-related tools that can help you.",
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_015i6aVA2niwzv4RG4DtnxDJ",
                "name": "tool_search_tool_regex",
                "input": {"pattern": "weather", "limit": 5},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_search_tool_result",
                "tool_use_id": "srvtoolu_015i6aVA2niwzv4RG4DtnxDJ",
                "content": {
                    "type": "tool_search_tool_search_result",
                    "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
                },
            },
            {"type": "text", "text": "Great! I found a weather tool."},
            {
                "type": "tool_use",
                "id": "toolu_01CrCNx4ntSaeeV9iArT4JfQ",
                "name": "get_weather",
                "input": {"location": "San Francisco"},
            },
        ],
        "usage": {
            "input_tokens": 1639,
            "output_tokens": 170,
            "server_tool_use": {"web_search_requests": 0},
        },
    }

    # Extract content
    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify text extraction (should concatenate both text blocks)
    assert "I'll search for weather-related tools" in text
    assert "Great! I found a weather tool" in text

    # Verify tool calls (should have both server_tool_use and tool_use)
    assert len(tool_calls) == 2
    assert tool_calls[0]["function"]["name"] == "tool_search_tool_regex"
    assert tool_calls[1]["function"]["name"] == "get_weather"

    # Verify web_search_results is None (this response has tool_search, not web_search)
    assert web_search_results is None

    # Verify usage calculation counts tool_search_requests from content
    usage = config.calculate_usage(
        usage_object=completion_response["usage"],
        reasoning_content=None,
        completion_response=completion_response,
    )

    assert usage.server_tool_use is not None
    assert usage.server_tool_use.web_search_requests == 0
    assert usage.server_tool_use.tool_search_requests == 1  # Counted from server_tool_use blocks


def test_caller_field_in_response():
    """Test that caller field is correctly parsed from tool_use blocks."""
    config = AnthropicConfig()

    # Mock response with programmatic tool call
    completion_response = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I'll query the database."},
            {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "query_database",
                "input": {"sql": "SELECT * FROM users"},
                "caller": {
                    "type": "code_execution_20250825",
                    "tool_id": "srvtoolu_abc",
                },
            },
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    (
        text,
        citations,
        thinking,
        reasoning,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    assert len(tool_calls) == 1
    assert tool_calls[0]["id"] == "toolu_123"
    assert tool_calls[0]["function"]["name"] == "query_database"
    assert "caller" in tool_calls[0]
    assert tool_calls[0]["caller"]["type"] == "code_execution_20250825"
    assert tool_calls[0]["caller"]["tool_id"] == "srvtoolu_abc"
    assert web_search_results is None




@pytest.mark.parametrize("input_update, expected_fresh", [({}, 1000), ({"input_tokens": 0}, 0), ({"input_tokens": 2000}, 2000)])
def test_streaming_iterator_persists_cumulative_usage_across_partial_chunks(input_update, expected_fresh):
    # litellm's speed="fast" request keyword is dropped (D6); the served speed comes from the reply.
    stream = a.ChatStream("claude-opus-4-8", messages=[], params={})
    start_usage = stream._handle_usage(
        {
            "input_tokens": 1000,
            "output_tokens": 1,
            "speed": "standard",
            "inference_geo": "us",
            "cache_creation_input_tokens": 3000,
            "cache_read_input_tokens": 2000,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 3000},
        }
    )
    delta_usage = stream._handle_usage({"output_tokens": 5, **input_update})
    assert start_usage.speed == "standard"
    assert delta_usage.speed == "standard"
    assert delta_usage.inference_geo == "us"
    assert delta_usage.prompt_tokens == expected_fresh + 5000
    assert delta_usage.completion_tokens == 5
    details = delta_usage.prompt_tokens_details
    assert (details.text_tokens, details.cached_tokens, details.cache_creation_tokens) == (expected_fresh, 2000, 3000)
    assert details.cache_creation_token_details.ephemeral_1h_input_tokens == 3000
    assert start_usage.prompt_tokens_details.text_tokens == 1000


import copy  # noqa: E402

CONVERTED_SYSTEM_NOTE = a.CONVERTED_SYSTEM_NOTE
ENCRYPTED_REASONING_SIGNATURE_PREFIX = "litellm_encrypted_reasoning:"


def encrypted_reasoning_signature(encrypted_content):
    # litellm reasoning_utils: the opaque value a Responses API reasoning item travels in.
    return f"{ENCRYPTED_REASONING_SIGNATURE_PREFIX}{encrypted_content}"


@pytest.fixture
def local_model_cost_map():
    return None


def _chat_request(config, model, messages):
    return body(model, messages)
    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    assert _texts(result["messages"][2]) == [CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


@pytest.mark.parametrize("empty_content", [[], None], ids=["empty-list", "none"])
def test_chat_flagged_model_anchors_a_system_on_an_empty_user_turn(
    local_model_cost_map: None, empty_content: list[object] | None
) -> None:
    messages: Final = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": empty_content},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]

    result: Final = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "system", "assistant", "user"]
    assert _texts(result["messages"][1]) == [REMINDER_TEXT]


def test_chat_flagged_model_converts_a_system_behind_a_user_turn_that_sends_nothing(local_model_cost_map: None) -> None:
    messages: Final = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]

    result: Final = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    assert _texts(result["messages"][0]) == [CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


USER_PART_BY_TYPE = {
    "text": {"type": "text", "text": "hello"},
    "image_url": {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    "document": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "hello"}},
    "file": {"type": "file", "file": {"file_data": "data:text/plain;base64,aGVsbG8=", "filename": "hello.txt"}},
    "input_audio": {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
    "video_url": {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
}


@pytest.mark.parametrize("part_type", sorted(USER_PART_BY_TYPE))
def test_chat_flagged_model_anchors_a_system_on_a_user_turn_exactly_when_that_turn_reaches_the_wire(
    local_model_cost_map, part_type
):
    part_only_turn = {"role": "user", "content": [USER_PART_BY_TYPE[part_type]]}
    tail = [{"role": "assistant", "content": "First answer"}, {"role": "user", "content": "Second question"}]

    without_reminder = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, [part_only_turn, *tail])
    with_reminder = _chat_request(
        AnthropicConfig(), FLAGGED_CLAUDE, [part_only_turn, {"role": "system", "content": REMINDER_TEXT}, *tail]
    )

    turn_reaches_wire = [m["role"] for m in without_reminder["messages"]] == ["user", "assistant", "user"]
    expected_roles = ["user", "system", "assistant", "user"] if turn_reaches_wire else ["user", "assistant", "user"]
    assert [m["role"] for m in with_reminder["messages"]] == expected_roles


ASSISTANT_TURN_BY_SHAPE = {
    "text": {"role": "assistant", "content": "First answer"},
    "tool-calls": {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    },
    "signed-thinking-part": {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
    "empty-string": {"role": "assistant", "content": ""},
    "whitespace-string": {"role": "assistant", "content": "   "},
    "empty-text-part": {"role": "assistant", "content": [{"type": "text", "text": ""}]},
    "none": {"role": "assistant", "content": None},
    "empty-list": {"role": "assistant", "content": []},
    "unsigned-thinking-part": {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}]},
    "signed-thinking-block": {
        "role": "assistant",
        "content": None,
        "thinking_blocks": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
    "redacted-thinking-block": {
        "role": "assistant",
        "content": None,
        "thinking_blocks": [{"type": "redacted_thinking", "data": "x"}],
    },
    "encrypted-thinking-part": {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hm", "signature": encrypted_reasoning_signature("abc")}],
    },
    "encrypted-redacted-thinking-block": {
        "role": "assistant",
        "content": None,
        "thinking_blocks": [{"type": "redacted_thinking", "data": encrypted_reasoning_signature("abc")}],
    },
    "unsigned-inline-part-hides-signed-block": {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hm"}],
        "thinking_blocks": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
    "inline-redacted-part-hides-redacted-block": {
        "role": "assistant",
        "content": [{"type": "redacted_thinking", "data": "x"}],
        "thinking_blocks": [{"type": "redacted_thinking", "data": "x"}],
    },
    "text-part-beside-signed-block": {
        "role": "assistant",
        "content": [{"type": "text", "text": "First answer"}],
        "thinking_blocks": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
}


@pytest.mark.parametrize("shape", sorted(ASSISTANT_TURN_BY_SHAPE))
def test_chat_flagged_model_keeps_a_system_exactly_when_the_assistant_turn_after_it_reaches_the_wire(
    local_model_cost_map, shape
):
    first_turn = {"role": "user", "content": "First question"}
    tail = [ASSISTANT_TURN_BY_SHAPE[shape], {"role": "user", "content": "Second question"}]

    without_reminder = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, [first_turn, *tail])
    with_reminder = _chat_request(
        AnthropicConfig(), FLAGGED_CLAUDE, [first_turn, {"role": "system", "content": REMINDER_TEXT}, *tail]
    )

    turn_reaches_wire = [m["role"] for m in without_reminder["messages"]] == ["user", "assistant", "user"]
    expected_roles = ["user", "system", "assistant", "user"] if turn_reaches_wire else ["user", "user"]
    assert [m["role"] for m in with_reminder["messages"]] == expected_roles
    if not turn_reaches_wire:
        assert _texts(with_reminder["messages"][0]) == ["First question", CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


def test_chat_flagged_model_merges_adjacent_system_messages(local_model_cost_map):
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        {"role": "system", "content": "Reminder one."},
        {"role": "system", "content": "Reminder two."},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]

    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "system", "assistant", "user"]
    assert _texts(result["messages"][1]) == ["Reminder one.", "Reminder two."]


def test_chat_unflagged_model_keeps_tool_result_first_when_system_precedes_tool_message(local_model_cost_map):
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "user", "content": "Thanks"},
    ]

    result = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    blocks = result["messages"][2]["content"]
    assert blocks[0]["type"] == "tool_result"
    assert blocks[0]["tool_use_id"] == "call_1"
    assert _texts(result["messages"][2]) == [CONVERTED_SYSTEM_NOTE, REMINDER_TEXT, "Thanks"]


def test_chat_transform_request_does_not_mutate_caller_messages(local_model_cost_map):
    messages = _reminder_conversation()
    snapshot = copy.deepcopy(messages)

    _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert messages == snapshot


_CHAT_CONFIGS = [
    pytest.param(AnthropicConfig, UNFLAGGED_CLAUDE, id="anthropic-unflagged"),
    pytest.param(AnthropicConfig, FLAGGED_CLAUDE, id="anthropic-flagged"),
]


@pytest.mark.parametrize("config_cls, model", _CHAT_CONFIGS)
def test_chat_mid_conversation_system_keeps_earlier_turns_a_prefix_of_the_next_request(
    local_model_cost_map, config_cls, model
):
    """The provider-side prompt cache is a prefix match over ``system`` +
    ``messages``. Whatever the policy for the reminder, turn N's request must
    stay a prefix of turn N+1's request or the whole conversation is re-billed.

    Anthropic combines consecutive same-role messages into one turn, so the
    cache-relevant sequence is ``(role, content block)`` pairs, not the message
    list: a reminder that joins the preceding user turn still extends the prefix.
    """
    conversation = _reminder_conversation()

    earlier = _chat_request(config_cls(), model, copy.deepcopy(conversation[:4]))
    later = _chat_request(config_cls(), model, copy.deepcopy(conversation))

    assert later["system"] == earlier["system"]
    earlier_blocks = _role_block_pairs(earlier["messages"])
    later_blocks = _role_block_pairs(later["messages"])
    assert later_blocks[: len(earlier_blocks)] == earlier_blocks
    assert len(later_blocks) > len(earlier_blocks)


def _role_block_pairs(messages: list[dict]) -> list[tuple[str, object]]:
    return [
        (message["role"], block)
        for message in messages
        for block in (message["content"] if isinstance(message["content"], list) else [message["content"]])
    ]


def _thinking_reply(text: str) -> dict:
    return {
        "role": "assistant",
        "content": text,
        "thinking_blocks": [{"type": "thinking", "thinking": "Working it out.", "signature": f"sig-{text}"}],
    }


def _preserved_thinking_turns(reminder_after_user: bool) -> tuple[list[dict], list[dict], list[dict]]:
    turn_n = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "First question"}]
    reminder = {"role": "system", "content": REMINDER_TEXT}
    second_question = {"role": "user", "content": "Second question"}
    second_turn = [second_question, reminder] if reminder_after_user else [reminder, second_question]
    turn_n_plus_one = [*turn_n, _thinking_reply("First answer"), *second_turn]
    turn_n_plus_two = [
        *turn_n_plus_one,
        _thinking_reply("Second answer"),
        {"role": "user", "content": "Third question"},
    ]
    return turn_n, turn_n_plus_one, turn_n_plus_two


def _replayed_prefix(request: dict, message_count: int) -> str:
    replayed = {
        "system": request.get("system"),
        "tools": request.get("tools"),
        "messages": request["messages"][:message_count],
    }
    return json.dumps(replayed, sort_keys=True)


def _assert_prefix_stable(requests: list[dict]) -> None:
    for earlier, later in zip(requests, requests[1:]):
        count = len(earlier["messages"])
        assert _replayed_prefix(later, count) == _replayed_prefix(earlier, count)


@pytest.mark.parametrize("reminder_after_user", [True, False])
def test_chat_flagged_model_replays_a_byte_identical_prefix_around_a_mid_conversation_reminder(
    local_model_cost_map, reminder_after_user
):
    """Preserved thinking binds each signed block to the request prefix it was created
    under (``system``, ``tools`` and the earlier messages), so turn N's transformed
    request must be a byte-identical prefix of turn N+1's or the block is dropped."""
    requests = [
        AnthropicConfig().transform_request(
            model="claude-fable-5-1", messages=copy.deepcopy(turn), optional_params={}, litellm_params={}, headers={}
        )
        for turn in _preserved_thinking_turns(reminder_after_user)
    ]

    _assert_prefix_stable(requests)
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user", "system"]
    assert [m["role"] for m in requests[2]["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]



def anthropic_messages_pt(messages, model, llm_provider):
    # litellm's message converter is literllm's _convert_messages (system split off).
    return a._convert_messages(model, messages)[1]

def test_compaction_block_request_transformation():
    """
    Test that compaction blocks from provider_specific_fields are correctly
    transformed back to Anthropic format in requests.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What is the weather in San Francisco?"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "I don't have access to real-time data."}],
            "provider_specific_fields": {
                "compaction_blocks": [
                    {
                        "type": "compaction",
                        "content": "Summary of the conversation: The user requested help building a web scraper...",
                    }
                ]
            },
        },
        {"role": "user", "content": "What about New York?"},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-opus-4-6", llm_provider="anthropic")

    # Find the assistant message
    assistant_message = None
    for msg in result:
        if msg["role"] == "assistant":
            assistant_message = msg
            break

    assert assistant_message is not None
    assert "content" in assistant_message
    assert isinstance(assistant_message["content"], list)

    # Verify compaction block is at the beginning
    assert assistant_message["content"][0]["type"] == "compaction"
    assert "Summary of the conversation" in assistant_message["content"][0]["content"]

    # Verify text content follows
    text_blocks = [c for c in assistant_message["content"] if c.get("type") == "text"]
    assert len(text_blocks) > 0
    assert "I don't have access to real-time data" in text_blocks[0]["text"]


def test_compaction_block_with_other_content_types():
    """
    Test that compaction blocks work alongside other content types like thinking blocks and tool calls.
    """
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {"type": "compaction", "content": "Summary of previous conversation..."},
            {"type": "thinking", "thinking": "Let me think about this..."},
            {"type": "text", "text": "Based on my analysis..."},
            {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "get_weather",
                "input": {"location": "San Francisco"},
            },
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify all content types are extracted
    assert compaction_blocks is not None
    assert len(compaction_blocks) == 1
    assert thinking_blocks is not None
    assert len(thinking_blocks) == 1
    assert "Based on my analysis" in text
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"


def test_compaction_block_empty_list_not_added():
    """
    Test that empty compaction_blocks list is not added to provider_specific_fields.
    """
    import httpx


    config = AnthropicConfig()

    # Response without compaction blocks
    completion_response = {
        "id": "msg_no_compaction",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-6",
        "content": [{"type": "text", "text": "Just a regular response."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    raw_response = httpx.Response(status_code=200, headers={})
    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify compaction_blocks is not in provider_specific_fields when there are none
    provider_fields = result.choices[0].message.provider_specific_fields
    if provider_fields:
        assert "compaction_blocks" not in provider_fields or provider_fields.get("compaction_blocks") is None


def test_advisor_tool_result_preserved_in_response():
    """advisor_tool_result blocks are preserved in tool_results (not dropped)."""
    config = AnthropicConfig()
    completion_response = {
        "content": [
            {"type": "text", "text": "Consulting advisor."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_abc123",
                "name": "advisor",
                "input": {},
            },
            {
                "type": "advisor_tool_result",
                "tool_use_id": "srvtoolu_abc123",
                "content": {
                    "type": "advisor_result",
                    "text": "Use a channel-based pattern.",
                },
            },
            {"type": "text", "text": "Here is the implementation."},
        ]
    }
    text, _, _, _, tool_calls, _, tool_results, _ = config.extract_response_content(completion_response)
    assert "Consulting advisor." in text
    assert "Here is the implementation." in text
    # server_tool_use (advisor) should be a tool_call
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "advisor"
    assert tool_calls[0]["id"] == "srvtoolu_abc123"
    # advisor_tool_result should be in tool_results
    assert tool_results is not None
    assert len(tool_results) == 1
    assert tool_results[0]["type"] == "advisor_tool_result"
    assert tool_results[0]["tool_use_id"] == "srvtoolu_abc123"




def test_completion_surfaces_response_citations_in_provider_specific_fields(wire):
    citation = {
        "type": "char_location",
        "cited_text": "The grass is green. ",
        "document_index": 0,
        "document_title": "My Document",
        "start_char_index": 0,
        "end_char_index": 20,
    }
    document = {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "The grass is green. The sky is blue."},
        "title": "My Document",
        "context": "This is a trustworthy document.",
        "citations": {"enabled": True},
    }
    wire.reply(
        json=_anthropic_message_body(
            [{"type": "text", "text": "According to the document, "}, {"type": "text", "text": "the grass is green", "citations": [citation]}],
            "end_turn",
        )
    )
    result = literllm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="test-key",
        api_base=wire.url,
        messages=[{"role": "user", "content": [document, {"type": "text", "text": "What color is the grass?"}]}],
    )
    assert wire.requests[-1].json()["messages"] == [{"role": "user", "content": [document, {"type": "text", "text": "What color is the grass?"}]}]
    assert result.choices[0].message.content == "According to the document, the grass is green"
    assert result.choices[0].message.provider_specific_fields["citations"] == [[{**citation, "supported_text": "the grass is green"}]]
def test_strip_advisor_blocks_when_no_advisor_tool():
    """
    Auto-strip removes server_tool_use(advisor) + advisor_tool_result blocks when
    advisor tool is absent, preventing Anthropic 400 on follow-up turns.
    """
    strip_advisor_blocks_from_messages = a.strip_advisor_blocks

    messages = [
        {"role": "user", "content": "Build a worker pool."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me consult the advisor."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_abc123",
                    "name": "advisor",
                    "input": {},
                },
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "srvtoolu_abc123",
                    "content": {"type": "advisor_result", "text": "Use channels."},
                },
                {"type": "text", "text": "Here is the implementation."},
            ],
        },
    ]
    result = strip_advisor_blocks_from_messages(messages)
    assistant_content = result[1]["content"]
    types = [b["type"] for b in assistant_content]
    assert "server_tool_use" not in types
    assert "advisor_tool_result" not in types
    assert "text" in types
    assert len(assistant_content) == 2


def test_strip_advisor_blocks_no_op_when_no_advisor_blocks():
    """strip_advisor_blocks_from_messages is a no-op when no advisor blocks exist."""
    strip_advisor_blocks_from_messages = a.strip_advisor_blocks

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hi there"},
                {
                    "type": "tool_use",
                    "id": "toolu_abc",
                    "name": "get_weather",
                    "input": {"location": "SF"},
                },
            ],
        },
    ]
    original_content = [dict(b) for b in messages[1]["content"]]
    result = strip_advisor_blocks_from_messages(messages)
    assert result[1]["content"] == original_content


# ---------------------------------------------------------------------------
# Tool-name sanitization for Anthropic compatibility (^[a-zA-Z0-9_-]{1,128}$)
# Repro: Slack-bot agent sent an MCP tool named
# "github_openapi_mcp-actions/download-job-logs-for-workflow-run" which 400'd
# with `tools.N.custom.name: String should match pattern`.
# ---------------------------------------------------------------------------



@pytest.mark.parametrize("drop_params", [False], ids=["kept-for-the-provider"])  # the drop_params=True row is D6
def test_transform_request_drops_an_advisor_block_with_a_list_id_only_under_drop_params(drop_params):
    list_id_result = {"type": "advisor_tool_result", "tool_use_id": ["srvtoolu_01"], "content": "ok"}
    result = body(
        "claude-sonnet-5-5",
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [{"type": "server_tool_use", "id": "srvtoolu_01", "name": "advisor", "input": {}}, list_id_result, {"type": "text", "text": "done"}],
            },
            {"role": "user", "content": "and now?"},
        ],
        max_tokens=64,
    )
    assert [block["type"] for block in result["messages"][1]["content"]] == ["advisor_tool_result", "text"]


def test_add_code_execution_tool():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this sheet?"},
                {"type": "container_upload", "file_id": "file_011CPd1KVEsbD8MjfZSwBd1u"},
            ],
        }
    ]
    tools = a.add_code_execution_tool(messages=messages, tools=[])
    assert len(tools) == 1
    assert tools[0]["type"] == "code_execution_20250522"


def test_should_strip_billing_metadata_by_provider():
    # The AnthropicConfig row (first-party Anthropic keeps the billing header);
    # the other rows are other providers (D1) or the messages endpoint.
    system, _ = a._convert_messages(
        "claude-sonnet-4-5",
        [{"role": "system", "content": [BILLING_HEADER_BLOCK, {"type": "text", "text": "real"}]}, {"role": "user", "content": "hi"}],
    )
    assert system[0] == BILLING_HEADER_BLOCK


def _parsed_choice(
    content: list[dict[str, object]], stop_reason: str, tool_name_reverse_map: dict[str, str] | None = None
) :
    anthropic_response: Final = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    raw_response: Final = MagicMock(spec=httpx.Response)
    raw_response.json.return_value = anthropic_response
    raw_response.status_code = 200
    raw_response.headers = {}
    choice: Final = (
        AnthropicConfig()
        .transform_parsed_response(
            completion_response=anthropic_response,
            raw_response=raw_response,
            model_response=ModelResponse(),
            json_mode=False,
            prefix_prompt=None,
            tool_name_reverse_map=tool_name_reverse_map,
        )
        .choices[0]
    )

    return choice


def _parsed_assistant_message(
    content: list[dict[str, object]], stop_reason: str, tool_name_reverse_map: dict[str, str] | None = None
) :
    return _parsed_choice(content, stop_reason, tool_name_reverse_map).message


_WEATHER_TOOL_USE: Final = {
    "type": "tool_use",
    "id": "toolu_01Weather",
    "name": "get_weather",
    "input": {"city": "Paris"},
}


def _web_search_turn(last_block: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"type": "server_tool_use", "id": "srvtoolu_01Web", "name": "web_search", "input": {"query": "Paris facts"}},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_01Web",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/paris",
                    "title": "Paris",
                    "encrypted_content": "EqgfCioIARgB",
                    "page_age": None,
                }
            ],
        },
        dict(last_block),
    ]


@pytest.mark.parametrize(
    ("server_call_answered", "client_call_answered", "modify_params"),
    [
        pytest.param(False, True, False, id="client_answers_its_own_call"),
        pytest.param(True, True, False, id="client_also_answers_the_server_call"),
    ],
)
@pytest.mark.parametrize(
    "content",
    [_tool_search_turn(["get_weather"], _WEATHER_TOOL_USE), _web_search_turn(_WEATHER_TOOL_USE)],
    ids=["tool_search", "web_search"],
)
def test_server_tool_result_round_trips_right_after_its_call(
    content: list[dict[str, object]],
    server_call_answered: bool,
    client_call_answered: bool,
    modify_params: bool,
    monkeypatch: pytest.MonkeyPatch,
):

    message: Final = _parsed_assistant_message(content, "tool_use")
    server_answer: Final = {"role": "tool", "tool_call_id": content[0]["id"], "content": "Error: unknown tool"}
    client_answer: Final = {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"}

    replayed: Final = anthropic_messages_pt(
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            *((server_answer,) if server_call_answered else ()),
            *((client_answer,) if client_call_answered else ()),
        ],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )
    assert replayed[1]["content"] == content
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert [block["tool_use_id"] for block in replayed[2]["content"]] == ["toolu_01Weather"]


_FETCH_STILL_WAITING_ON_ITS_RESULT: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_01Fetch",
    "name": "web_fetch",
    "input": {"url": "https://example.com/"},
}


@pytest.mark.parametrize("modify_params", [False])  # modify_params=True rows are D6
def test_server_call_still_waiting_on_its_result_is_replayed_as_a_server_call(
    modify_params: bool, monkeypatch: pytest.MonkeyPatch
):
    content: Final = [_FETCH_STILL_WAITING_ON_ITS_RESULT, _WEATHER_TOOL_USE]
    message: Final = _parsed_assistant_message(content, "tool_use")

    replayed: Final = _replayed(
        {"role": "user", "content": "Fetch example.com, then tell me the weather in Paris"},
        message.model_dump(),
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
    )

    assert replayed[1]["content"] == content
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert [block["tool_use_id"] for block in replayed[2]["content"]] == ["toolu_01Weather"]


_FETCH_AND_WEATHER_THINKING: Final = {
    "type": "thinking",
    "thinking": "Fetch the page, then check the weather.",
    "signature": "sig_fetch_weather",
}
_CHECKING_BOTH: Final = {"type": "text", "text": "Checking both."}


@pytest.mark.parametrize("thinking_inline", [False, True], ids=["thinking_blocks", "inline_thinking"])
def test_tool_use_turn_waiting_on_a_server_call_keeps_its_thinking_and_both_calls(thinking_inline: bool):
    parsed: Final = _parsed_assistant_message(
        [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH, _FETCH_STILL_WAITING_ON_ITS_RESULT, _WEATHER_TOOL_USE], "tool_use"
    ).model_dump()
    message: Final = (
        {**parsed, "thinking_blocks": None, "content": [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH]}
        if thinking_inline
        else parsed
    )

    replayed: Final = _replayed(
        {"role": "user", "content": "Fetch example.com, then tell me the weather in Paris"},
        message,
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
    )

    assistant_content: Final = replayed[1]["content"]
    assert assistant_content[:2] == [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH]
    assert sorted(assistant_content[2:], key=lambda block: block["id"]) == [
        _FETCH_STILL_WAITING_ON_ITS_RESULT,
        _WEATHER_TOOL_USE,
    ]
    assert [block["tool_use_id"] for block in replayed[2]["content"]] == ["toolu_01Weather"]


_PARIS_TEXT: Final = "Paris is the capital of France."
_PARIS_ANSWER: Final[Mapping[str, str]] = {"type": "text", "text": _PARIS_TEXT}


@pytest.mark.parametrize(
    ("content", "stop_reason", "expected_tool_call_ids", "expected_finish_reason"),
    [
        pytest.param(_web_search_turn(_PARIS_ANSWER), "end_turn", [], "stop", id="web_search_then_answer"),
        pytest.param(
            _web_search_turn(_WEATHER_TOOL_USE),
            "tool_use",
            ["toolu_01Weather"],
            "tool_calls",
            id="web_search_then_tool",
        ),
        pytest.param([_WEATHER_TOOL_USE], "tool_use", ["toolu_01Weather"], "tool_calls", id="client_tool_only"),
    ],
)
def test_server_tool_use_is_not_returned_as_a_client_tool_call(
    content: list[dict[str, object]],
    stop_reason: str,
    expected_tool_call_ids: list[str],
    expected_finish_reason: str,
):
    choice: Final = _parsed_choice(content, stop_reason)

    assert (choice.message.tool_calls is None) == (not expected_tool_call_ids)
    assert [call.id for call in choice.message.tool_calls or ()] == expected_tool_call_ids
    assert choice.finish_reason == expected_finish_reason
    assert [
        (call["id"], call["function"].get("name"), call["function"].get("arguments"))
        for call in anthropic_server_tool_call_params(choice.message)
    ] == [
        (block["id"], block["name"], json.dumps(block["input"]))
        for block in content
        if block["type"] == "server_tool_use"
    ]
    if not expected_tool_call_ids:
        assert choice.message.content == _PARIS_TEXT


def _replayed(*messages: Mapping[str, object]) -> list:
    return anthropic_messages_pt(
        messages=cast(list[AllMessageValues], list(messages)),  # cast-ok: replays history the way clients send it back
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )


def test_web_search_answer_round_trips_without_any_client_tool_call():
    message: Final = _parsed_assistant_message(_web_search_turn(_PARIS_ANSWER), "end_turn")

    replayed: Final = _replayed(
        {"role": "user", "content": "Tell me about Paris"},
        message.model_dump(),
        {"role": "user", "content": "And Lyon?"},
    )

    assert _block_ids(replayed[1], "server_tool_use", "id") == ["srvtoolu_01Web"]
    assert _block_ids(replayed[1], "web_search_tool_result", "tool_use_id") == ["srvtoolu_01Web"]
    assert [
        message_field(block, "text")
        for block in parts_of(replayed[1]["content"])
        if message_field(block, "type") == "text"
    ] == [_PARIS_TEXT]


def _block_ids(message: Mapping[str, object], block_type: str, id_key: str) -> list[str]:
    return sorted(
        block_id
        for block in parts_of(message["content"])
        if message_field(block, "type") == block_type and isinstance(block_id := message_field(block, id_key), str)
    )


def _as_returned_before_server_tool_calls_moved(message: Message) -> Mapping[str, object]:
    dumped: Final[Mapping[str, object]] = message.model_dump()
    provider_fields: Final = validated_object_mapping(dumped.get("provider_specific_fields")) or {}
    return {
        **dumped,
        "tool_calls": [*anthropic_server_tool_call_params(message), *parts_of(dumped.get("tool_calls"))],
        "provider_specific_fields": {
            key: value for key, value in provider_fields.items() if key != "server_tool_calls"
        },
    }


_SEARCH_THAT_FOUND_NOTHING: Final = _tool_search_turn(
    [], {"type": "text", "text": "I have no tool that books flights."}
)


@pytest.mark.parametrize(
    ("follow_ups", "modify_params", "server_tool_use_ids"),
    [
        pytest.param(
            ({"role": "tool", "tool_call_id": "srvtoolu_01Search", "content": "no tool found"},),
            False,
            [],
            id="client_answers_a_search_that_found_nothing",
        ),
        pytest.param(
            (
                {"role": "tool", "tool_call_id": "srvtoolu_01Search", "content": "no tool found"},
                {"role": "user", "content": "Book it anyway"},
            ),
            False,
            ["srvtoolu_01Search"],
            id="client_answers_a_search_that_found_nothing_and_writes_again",
        ),
    ],
)
def test_replayed_search_that_found_nothing_answers_every_tool_use_and_ends_on_a_user_turn(
    follow_ups: tuple[dict[str, str], ...],
    modify_params: bool,
    server_tool_use_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    message: Final = _parsed_assistant_message(_SEARCH_THAT_FOUND_NOTHING, "end_turn")

    replayed: Final = _replayed(
        {"role": "user", "content": "Find a tool and use it"},
        _as_returned_before_server_tool_calls_moved(message),
        *follow_ups,
    )
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert _block_ids(replayed[2], "tool_result", "tool_use_id") == _block_ids(replayed[1], "tool_use", "id")
    assert _block_ids(replayed[1], "server_tool_use", "id") == server_tool_use_ids


def _function_tool(name: str) -> dict[str, object]:
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
        "defer_loading": True,
    }


def _anthropic_request_after(
    assistant_content: list[dict[str, object]], stop_reason: str, tool_names: tuple[str, ...] | None
) -> dict[str, object]:
    config: Final = AnthropicConfig()
    message: Final = _parsed_assistant_message(assistant_content, stop_reason)
    answers: Final = [
        {"role": "tool", "tool_call_id": block["id"], "content": "18C"}
        for block in assistant_content
        if block["type"] == "tool_use"
    ]
    optional_params: Final = (
        {}
        if tool_names is None
        else config.map_openai_params(
            non_default_params={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    *map(_function_tool, tool_names),
                ]
            },
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        )
    )
    return config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            *answers,
            {"role": "user", "content": "And in Osaka?"},
        ],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize(
    ("tool_names", "search_replayed"),
    [
        pytest.param(("get_weather", "get_local_time"), True, id="every_loaded_tool_is_still_sent"),
        pytest.param(("get_local_time",), False, id="a_loaded_tool_is_no_longer_sent"),
        pytest.param(None, False, id="no_tools_so_litellm_sends_a_dummy_tool"),
    ],
)
def test_replayed_tool_search_is_sent_only_while_every_tool_it_loaded_is_still_sent(
    tool_names: tuple[str, ...] | None, search_replayed: bool
):
    search_turn: Final = _tool_search_turn(["get_weather"], _WEATHER_TOOL_USE)

    request: Final = _anthropic_request_after(search_turn, "tool_use", tool_names)

    assert request["messages"][1]["content"] == (search_turn if search_replayed else [_WEATHER_TOOL_USE])
    assert [block["type"] for block in request["messages"][2]["content"]] == ["tool_result", "text"]


def test_replayed_tool_search_turn_that_held_only_the_search_is_dropped_once_its_tool_is_no_longer_sent():
    request: Final = _anthropic_request_after(_tool_search_turn(["get_weather"], _WEATHER_TOOL_USE)[:2], "end_turn", ())

    assert [message["role"] for message in request["messages"]] == ["user", "user"]
    assert "srvtoolu_01Search" not in json.dumps(request["messages"])


def test_replayed_tool_search_result_litellm_cannot_read_is_sent_as_the_client_replayed_it():
    unreadable_result: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {"tool_references": "get_weather"},
    }
    message: Final = _parsed_assistant_message(_tool_search_turn(["get_weather"], _WEATHER_TOOL_USE), "tool_use")
    provider_fields: Final = {**(message.provider_specific_fields or {}), "tool_results": [unreadable_result]}
    replayed: Final = Message(**{**message.model_dump(), "provider_specific_fields": provider_fields})
    config: Final = AnthropicConfig()

    request: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            replayed.model_dump(),
            {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={"tools": [_function_tool("get_local_time")]},
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    assert unreadable_result in request["messages"][1]["content"]


_CODE_EXECUTION_BLOCKS: Final = [
    {
        "type": "server_tool_use",
        "id": "srvtoolu_01Bash",
        "name": "bash_code_execution",
        "input": {"command": "python3 -c 'print(2 + 2)'"},
    },
    {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": "srvtoolu_01Bash",
        "content": {"type": "bash_code_execution_result", "stdout": "4\n", "stderr": "", "return_code": 0},
    },
]


@pytest.mark.parametrize(
    ("code_execution_blocks", "code_interpreter_call_ids"),
    [
        pytest.param([], None, id="tool_search_only"),
        pytest.param(_CODE_EXECUTION_BLOCKS, ["srvtoolu_01Bash"], id="tool_search_and_code_execution"),
    ],
)
def test_parsed_tool_search_turn_adds_code_interpreter_results_only_for_code_execution(
    code_execution_blocks: list[dict[str, object]], code_interpreter_call_ids: list[str] | None
):
    search_turn: Final = _tool_search_turn(["get_weather"], {"type": "text", "text": "2 + 2 is 4"})
    message: Final = _parsed_assistant_message([*code_execution_blocks, *search_turn], "end_turn")
    code_interpreter_results: Final = message.provider_specific_fields.get("code_interpreter_results")

    assert search_turn[1] in message.provider_specific_fields["tool_results"]
    assert (
        None if code_interpreter_results is None else [call.id for call in code_interpreter_results]
    ) == code_interpreter_call_ids




ANTHROPIC_TOOL_SEARCH_TOOL_TYPES = frozenset(("tool_search_tool_regex_20251119", "tool_search_tool_bm25_20251119"))


def _openai_tool_search_with_deferred_functions(search_tools=({"type": "tool_search", "execution": "server"},)):
    return [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}, "defer_loading": True},
        *search_tools,
        {"type": "function", "function": {"name": "get_stock_price", "parameters": {"type": "object", "properties": {}}, "defer_loading": True}},
        {"type": "namespace", "name": "crm", "tools": [{"type": "function", "name": "lookup_customer", "parameters": {"type": "object", "properties": {}}, "defer_loading": True}]},
    ]


_DEFERRED_FUNCTION_NAMES = ["get_weather", "get_stock_price", "lookup_customer"]


def _search_tools_sent(tools):
    return [{"type": t["type"], "name": t["name"]} for t in tools if t.get("type") in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES]


def _deferral_by_function_name(tools):
    return {t["name"]: t.get("defer_loading") for t in tools if t.get("type") not in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES}


@pytest.mark.parametrize(
    "search_tools",
    [
        pytest.param(({"type": "tool_search", "execution": "server"},), id="one-search-item"),
        pytest.param(({"type": "tool_search"}, {"type": "tool_search", "execution": "server"}), id="two-search-items"),
    ],
)
def test_map_openai_params_sends_one_anthropic_search_tool_and_keeps_deferral_on_a_route_that_runs_it(search_tools):
    # The AnthropicConfig row; Bedrock, Vertex AI and Azure rows are out of scope (D1).
    tools = mapped("claude-sonnet-5-5", tools=_openai_tool_search_with_deferred_functions(search_tools))["tools"]
    assert _search_tools_sent(tools) == [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}]
    assert _deferral_by_function_name(tools) == dict.fromkeys(_DEFERRED_FUNCTION_NAMES, True)


@pytest.mark.parametrize("native_type", sorted(ANTHROPIC_TOOL_SEARCH_TOOL_TYPES))
@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-3-haiku-20240307"], ids=["model-with-tool-search", "model-without-tool-search"])
def test_map_openai_params_lets_a_native_anthropic_search_tool_replace_the_openai_one(model, native_type):
    native_name = native_type.removesuffix("_20251119")
    tools = mapped(
        model,
        tools=_openai_tool_search_with_deferred_functions(({"type": "tool_search", "execution": "server"}, {"type": native_type, "name": native_name})),
    )["tools"]
    assert _search_tools_sent(tools) == [{"type": native_type, "name": native_name}]
    assert _deferral_by_function_name(tools) == dict.fromkeys(_DEFERRED_FUNCTION_NAMES, True)


@pytest.mark.parametrize(
    ("model", "execution"),
    [
        pytest.param("claude-3-haiku-20240307", "server", id="model-without-tool-search"),
        pytest.param("claude-sonnet-5-5", "client", id="client-executed-search"),
        pytest.param("claude-sonnet-5-5", 123, id="malformed-execution-search"),
    ],
)
def test_map_openai_params_answers_400_for_an_openai_tool_search_tool_it_cannot_run(model, execution):
    with pytest.raises(exceptions.UnsupportedParamsError) as raised:
        mapped(model, tools=_openai_tool_search_with_deferred_functions(({"type": "tool_search", "execution": execution},)))
    assert raised.value.status_code == 400
    assert "tool_search" in str(raised.value)
    assert "drop_params: true" in str(raised.value)
    assert ("supports_tool_search: true" in str(raised.value)) is (execution == "server")
def test_a_renamed_tool_leaves_tool_results_without_tool_references_as_claude_sent_them():
    errored_search: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {"type": "tool_search_tool_result_error", "error_code": "unavailable"},
    }
    results: Final = [_CODE_EXECUTION_BLOCKS[1], errored_search]
    message: Final = _parsed_assistant_message(
        [
            *_CODE_EXECUTION_BLOCKS,
            _tool_search_turn([], _WEATHER_TOOL_USE)[0],
            errored_search,
            {**_WEATHER_TOOL_USE, "name": "weather_get"},
        ],
        "tool_use",
        {"weather_get": "weather.get"},
    )
    config: Final = AnthropicConfig()

    request: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    _function_tool("weather.get"),
                ]
            },
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    assert message.provider_specific_fields["tool_results"] == results
    assert message.tool_calls[-1].function.name == "weather.get"
    sent: Final = request["messages"][1]["content"]
    assert [block for block in sent if block["type"].endswith("_tool_result")] == results
    assert [block["name"] for block in sent if block["type"] == "tool_use"] == ["weather_get"]


@pytest.mark.parametrize(
    ("last_block", "stop_reason"),
    [
        pytest.param(dict(_PARIS_ANSWER), "end_turn", id="search_then_answer"),
        pytest.param({**_WEATHER_TOOL_USE, "name": "weather_get"}, "tool_use", id="search_then_tool"),
    ],
)
def test_a_renamed_tool_keeps_the_replayed_search_that_loaded_it(last_block: dict[str, object], stop_reason: str):
    search_turn: Final = _tool_search_turn(["weather_get"], last_block)
    message: Final = _parsed_assistant_message(search_turn, stop_reason, {"weather_get": "weather.get"})
    answers: Final = (
        [{"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"}] if stop_reason == "tool_use" else []
    )
    config: Final = AnthropicConfig()

    request: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            *answers,
            {"role": "user", "content": "And in Osaka?"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    _function_tool("weather.get"),
                ]
            },
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    sent: Final = request["messages"][1]["content"]
    assert [block for block in sent if block["type"] == "tool_search_tool_result"] == [search_turn[1]]
    assert [block["id"] for block in sent if block["type"] == "server_tool_use"] == ["srvtoolu_01Search"]


def _parsed_tool_search_fields(
    content: list[dict[str, object]], tool_name_reverse_map: dict[str, str]
) -> tuple[object, list[str]]:
    message: Final = _parsed_assistant_message(content, "tool_use", tool_name_reverse_map)
    return message.provider_specific_fields["tool_results"], [call.function.name for call in message.tool_calls]


def _streamed_tool_search_fields(
    content: list[dict[str, object]], tool_name_reverse_map: dict[str, str]
) -> tuple[object, list[str]]:
    iterator: Final = ModelResponseIterator(None, sync_stream=True, tool_name_reverse_map=tool_name_reverse_map)
    events: Final = chain.from_iterable(
        (
            {"type": "content_block_start", "index": index, "content_block": block},
            {"type": "content_block_stop", "index": index},
        )
        for index, block in enumerate(content)
    )
    deltas: Final = [iterator.chunk_parser(event).choices[0].delta for event in events]
    fields: Final = [delta.provider_specific_fields for delta in deltas if delta.provider_specific_fields]
    calls: Final = chain.from_iterable(delta.tool_calls or () for delta in deltas)
    return fields[-1]["tool_results"], [call.function.name for call in calls]


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_a_renamed_tool_search_result_keeps_claudes_names_so_an_older_proxy_accepts_the_replay(stream: bool):
    search_turn: Final = _tool_search_turn(["weather_get"], {**_WEATHER_TOOL_USE, "name": "weather_get", "input": {}})
    reverse_map: Final = {"weather_get": "weather.get"}

    tool_results, tool_names = (
        _streamed_tool_search_fields(search_turn, reverse_map)
        if stream
        else _parsed_tool_search_fields(search_turn, reverse_map)
    )

    assert tool_results == [search_turn[1]]
    assert tool_names == ["weather.get"]



# --- malformed message fields: the 400 that names the field (transformation.py
# non_string_message_field_error, malformed_thinking_blocks_error). litellm's
# modify_params / drop_params rows are not ported: literllm takes neither (D6).

from collections import deque  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from dataclasses import dataclass  # noqa: E402

_V_WEATHER_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "toolu_01", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
}
_V_ASK: Final = {"role": "user", "content": "Weather in Paris?"}
_V_KEPT_SEARCH_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "srvtoolu_01Search", "type": "function", "function": {"name": "tool_search_tool_bm25", "arguments": "{}"}}
    ],
    "provider_specific_fields": {
        "tool_results": [
            {
                "type": "tool_search_tool_result",
                "tool_use_id": "srvtoolu_01Search",
                "content": {"type": "tool_search_tool_search_result", "tool_references": []},
            }
        ]
    },
}
_V_REPLAYED_THINKING: Final = {"type": "thinking", "thinking": "The user said hi.", "signature": "sig-1"}


def _v_message(error):
    # litellm's AnthropicError.message, without literllm's class-name prefix.
    return error.message.removeprefix(f"literllm.{type(error).__name__}: ")

_V_SECOND_REPLAYED_THINKING: Final = {"type": "thinking", "thinking": "They want more.", "signature": "sig-2"}


def _v_search_answered_with(tool_call_id):
    return [
        _V_ASK,
        _V_KEPT_SEARCH_CALL,
        {"role": "tool", "tool_call_id": tool_call_id, "content": "found get_weather"},
        {"role": "user", "content": "Go on"},
    ]


def _v_orphan_answer_with(tool_call_id):
    return [
        _V_ASK,
        {"role": "assistant", "content": "Checking"},
        {"role": "tool", "tool_call_id": tool_call_id, "content": "sunny"},
        {"role": "user", "content": "Go on"},
    ]


def _v_replayed_turn(thinking_blocks):
    return [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "thinking_blocks": thinking_blocks},
        {"role": "user", "content": "Go on"},
    ]


def _v_two_replayed_turns(first, second):
    return [
        *_v_replayed_turn(first),
        {"role": "assistant", "content": "Sure", "thinking_blocks": second},
        {"role": "user", "content": "Thanks"},
    ]


def _v_replayed_signatures(converted):
    return [block.get("signature") for block in converted["messages"][1]["content"] if block["type"] == "thinking"]


def _v_turns_around_a_paused_search(**assistant_fields):
    return [
        {"role": "user", "content": "Find it"},
        {
            "role": "assistant",
            "content": "Searching",
            "tool_calls": [{"id": "srvtoolu_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}],
            **assistant_fields,
        },
        {"role": "user", "content": "Go on"},
    ]


def _v_replayed_response_turn(thinking_blocks):
    return [
        {"role": "user", "content": "Hi"},
        Message(role="assistant", content="Hello", thinking_blocks=thinking_blocks),
        {"role": "user", "content": "Go on"},
    ]


@dataclass(frozen=True)
class _ArrayLikeBlocks:
    blocks: tuple

    def __iter__(self):
        return iter(self.blocks)

    def __len__(self):
        return len(self.blocks)

    def __bool__(self):
        raise ValueError("The truth value of an array is ambiguous")


@dataclass(frozen=True)
class _IndexOnlyBlocks:
    blocks: tuple

    def __getitem__(self, position):
        return self.blocks[position]

    def __len__(self):
        return len(self.blocks)


@dataclass(frozen=True)
class _OneShotBlocks:
    blocks: Iterator
    size: int

    def __iter__(self):
        return self.blocks

    def __len__(self):
        return self.size

    def __contains__(self, item):
        return False


_MALFORMED_THINKING_BLOCKS: Final = (
    pytest.param("abc", "messages[1].thinking_blocks", "a list", "str", id="string"),
    pytest.param(_V_REPLAYED_THINKING, "messages[1].thinking_blocks", "a list", "dict", id="unwrapped_block"),
    pytest.param(0, "messages[1].thinking_blocks", "a list", "int", id="zero"),
    pytest.param(b"abc", "messages[1].thinking_blocks", "a list", "bytes", id="bytes"),
    pytest.param(bytearray(b"abc"), "messages[1].thinking_blocks", "a list", "bytearray", id="bytearray"),
    pytest.param({"abc"}, "messages[1].thinking_blocks", "a list", "set", id="set"),
    pytest.param(["abc"], "messages[1].thinking_blocks[0]", "an object", "str", id="string_block"),
    pytest.param([_V_REPLAYED_THINKING, 5], "messages[1].thinking_blocks[1]", "an object", "int", id="number_after_a_block"),
    pytest.param([["index"]], "messages[1].thinking_blocks[0]", "an object", "list", id="list_holding_a_stream_key"),
    pytest.param(
        [_V_REPLAYED_THINKING, ["index"]], "messages[1].thinking_blocks[1]", "an object", "list", id="stream_key_list_after_a_block"
    ),
)

# numpy_array row not ported: numpy is not installed beside literllm.
_ITERATORS_HOLDING_A_BAD_BLOCK: Final = (
    pytest.param(lambda: map(str, ["abc"]), id="map"),
    pytest.param(lambda: (block for block in ("abc",)), id="generator"),
    pytest.param(lambda: {"a": "abc"}.values(), id="dict_values"),
)


@pytest.mark.parametrize(
    ("messages", "field_path", "type_name"),
    [
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": ["user"], "content": "Go on"},
                {"role": "system", "content": "Answer in one sentence."},
            ],
            "messages[2].role",
            "list",
            id="list_role_before_a_later_system_message",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": ["user"], "content": "Go on"},
            ],
            "messages[2].role",
            "list",
            id="list_role",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": 123, "content": "Go on"},
                {"role": "system", "content": "Answer in one sentence."},
            ],
            "messages[2].role",
            "int",
            id="int_role_before_a_later_system_message",
        ),
        pytest.param(
            [*_v_orphan_answer_with({"id": "toolu_01"})[:3], {"role": True, "content": "Go on"}],
            "messages[3].role",
            "bool",
            id="bool_role_after_an_orphan_object_tool_call_id",
        ),
        pytest.param(
            _v_search_answered_with({"id": "srvtoolu_01Search"}),
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_after_a_kept_server_result",
        ),
        pytest.param(
            _v_search_answered_with(["srvtoolu_01Search"]),
            "messages[2].tool_call_id",
            "list",
            id="list_tool_call_id_after_a_kept_server_result",
        ),
        pytest.param(
            [_V_ASK, _V_WEATHER_CALL, {"role": "tool", "tool_call_id": {"id": "toolu_01"}, "content": "sunny"}],
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_answering_a_client_tool_call",
        ),
        pytest.param(
            [
                _V_ASK,
                _V_WEATHER_CALL,
                {"role": "function", "name": "get_weather", "tool_call_id": {"id": "toolu_01"}, "content": "sunny"},
            ],
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_on_a_function_message",
        ),
        pytest.param(
            [
                _V_ASK,
                {**_V_WEATHER_CALL, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "sunny"},
            ],
            "messages[1].tool_calls[0].id",
            "dict",
            id="object_assistant_tool_call_id",
        ),
        pytest.param(
            [
                _V_ASK,
                {**_V_WEATHER_CALL, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": 7}]},
                {"role": "tool", "tool_call_id": "7", "content": "sunny"},
            ],
            "messages[1].tool_calls[0].id",
            "int",
            id="int_assistant_tool_call_id",
        ),
        pytest.param(
            [*_v_orphan_answer_with({"id": "toolu_01"})[:3], {"role": ["user"], "content": "Go on"}],
            "messages[3].role",
            "list",
            id="list_role_after_an_orphan_object_tool_call_id",
        ),
        pytest.param(
            [
                *_v_orphan_answer_with({"id": "toolu_01"})[:3],
                {**_V_WEATHER_CALL, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "sunny"},
            ],
            "messages[3].tool_calls[0].id",
            "dict",
            id="object_assistant_tool_call_id_after_an_orphan_object_tool_call_id",
        ),
        pytest.param(
            [
                {**_V_ASK, "tool_call_id": {"id": "stray"}},
                _V_WEATHER_CALL,
                {"role": "tool", "tool_call_id": {"id": "toolu_01"}, "content": "sunny"},
            ],
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_after_a_stray_id_on_a_user_message",
        ),
        pytest.param(
            [
                {**_V_ASK, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": {"value": "stray"}}]},
                {**_V_WEATHER_CALL, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "sunny"},
            ],
            "messages[1].tool_calls[0].id",
            "dict",
            id="object_assistant_tool_call_id_after_stray_tool_calls_on_a_user_message",
        ),
        pytest.param(
            [_V_ASK, {"role": [], "content": "ok"}, {"role": "system", "content": "Be terse."}],
            "messages[1].role",
            "list",
            id="empty_list_role_before_a_system_message",
        ),
        pytest.param(
            [_V_ASK, {"role": {}, "content": "ok"}, {"role": "user", "content": "again"}],
            "messages[1].role",
            "dict",
            id="empty_object_role",
        ),
    ],
)
@pytest.mark.parametrize("model", [UNFLAGGED_CLAUDE, FLAGGED_CLAUDE])
def test_chat_transform_request_answers_400_naming_a_non_string_role_or_tool_call_id(
    local_model_cost_map, messages, field_path, type_name, model
):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(AnthropicConfig(), model, copy.deepcopy(messages))

    assert (raised.value.status_code, _v_message(raised.value)) == (
        400,
        f"Invalid type for '{field_path}': expected a string, got {type_name}",
    )


@pytest.mark.parametrize(
    ("malformed", "well_formed"),
    [
        pytest.param([{**_V_ASK, "tool_call_id": {"id": "stray"}}], [_V_ASK], id="stray_tool_call_id_on_a_user_message"),
        pytest.param(
            [{**_V_ASK, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]}],
            [_V_ASK],
            id="stray_tool_calls_on_a_user_message",
        ),
    ],
)
def test_chat_transform_request_keeps_converting_a_non_string_id_it_never_reads(
    local_model_cost_map, malformed, well_formed
):
    converted: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, copy.deepcopy(malformed))

    assert converted["messages"] == _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, copy.deepcopy(well_formed))["messages"]


@pytest.mark.parametrize(("thinking_blocks", "field_path", "expected", "type_name"), _MALFORMED_THINKING_BLOCKS)
@pytest.mark.parametrize("model", [UNFLAGGED_CLAUDE, FLAGGED_CLAUDE])
def test_chat_transform_request_answers_400_naming_a_malformed_thinking_blocks(
    local_model_cost_map, thinking_blocks, field_path, expected, type_name, model
):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(AnthropicConfig(), model, _v_replayed_turn(thinking_blocks))

    assert (raised.value.status_code, _v_message(raised.value)) == (
        400,
        f"Invalid type for '{field_path}': expected {expected}, got {type_name}",
    )


def test_chat_transform_request_ignores_thinking_blocks_on_a_turn_it_never_replays(local_model_cost_map):
    converted: Final = _chat_request(
        AnthropicConfig(), UNFLAGGED_CLAUDE, [{"role": "user", "content": "Hi", "thinking_blocks": "abc"}]
    )

    assert converted["messages"] == _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, [{"role": "user", "content": "Hi"}])["messages"]


def test_chat_transform_request_keeps_a_paused_turn_that_never_replays_its_thinking_blocks(local_model_cost_map):
    with_junk: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_turns_around_a_paused_search(thinking_blocks="abc"))
    without_blocks: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_turns_around_a_paused_search())

    assert with_junk["messages"] == without_blocks["messages"]


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param([_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING], id="list"),
        pytest.param((_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING), id="tuple"),
        pytest.param(deque([_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING]), id="deque"),
    ],
)
def test_chat_transform_request_replays_every_well_formed_thinking_block(local_model_cost_map, thinking_blocks):
    converted: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_replayed_turn(thinking_blocks))

    assert _v_replayed_signatures(converted) == ["sig-1", "sig-2"]


@pytest.mark.parametrize(
    "make_blocks",
    [
        pytest.param(lambda: {"a": _V_REPLAYED_THINKING, "b": _V_SECOND_REPLAYED_THINKING}.values(), id="dict_values"),
        pytest.param(lambda: iter([_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING]), id="iterator"),
        pytest.param(lambda: (block for block in (_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING)), id="generator"),
        pytest.param(lambda: _ArrayLikeBlocks((_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING)), id="array_like"),
        pytest.param(lambda: _IndexOnlyBlocks((_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING)), id="index_only"),
        pytest.param(lambda: _OneShotBlocks(iter((_V_REPLAYED_THINKING, _V_SECOND_REPLAYED_THINKING)), 2), id="one_shot"),
    ],
)
def test_chat_transform_request_replays_thinking_blocks_from_any_iterable(local_model_cost_map, make_blocks):
    converted: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_replayed_turn(make_blocks()))

    assert _v_replayed_signatures(converted) == ["sig-1", "sig-2"]


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="empty_list"),
        pytest.param("", id="empty_string"),
        pytest.param({}, id="empty_object"),
        pytest.param(b"", id="empty_bytes"),
        pytest.param(set(), id="empty_set"),
    ],
)
def test_chat_transform_request_treats_no_thinking_blocks_as_absent(local_model_cost_map, thinking_blocks):
    absent: Final = [{k: v for k, v in message.items() if k != "thinking_blocks"} for message in _v_replayed_turn(None)]

    assert (
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_replayed_turn(thinking_blocks))["messages"]
        == _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, absent)["messages"]
    )


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param("abc", id="string"),
        pytest.param(["abc"], id="string_block"),
        pytest.param([_V_REPLAYED_THINKING, "abc"], id="string_after_the_inline_block"),
    ],
)
def test_chat_transform_request_keeps_a_turn_whose_inline_thinking_replaces_malformed_blocks(
    local_model_cost_map, thinking_blocks
):
    def converted(turn):
        return _chat_request(
            AnthropicConfig(), UNFLAGGED_CLAUDE, [{"role": "user", "content": "Hi"}, turn, {"role": "user", "content": "Go on"}]
        )["messages"]

    inline: Final = {"role": "assistant", "content": [_V_REPLAYED_THINKING, {"type": "text", "text": "Hello"}]}

    assert converted({**inline, "thinking_blocks": thinking_blocks}) == converted(inline)


def test_chat_transform_request_keeps_the_real_field_error_behind_ignored_thinking_blocks(local_model_cost_map):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": [_V_REPLAYED_THINKING, {"type": "text", "text": "Hello"}],
                    "thinking_blocks": "abc",
                },
                {"role": "user", "content": "Go on"},
                {**_V_WEATHER_CALL, "tool_calls": [{**_V_WEATHER_CALL["tool_calls"][0], "id": ["toolu_01"]}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "rain"},
            ],
        )

    assert _v_message(raised.value) == "Invalid type for 'messages[3].tool_calls[0].id': expected a string, got list"


def test_chat_transform_request_names_malformed_thinking_blocks_on_a_response_message(local_model_cost_map):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_replayed_response_turn("abc"))

    assert _v_message(raised.value) == "Invalid type for 'messages[1].thinking_blocks': expected a list, got str"


def test_chat_transform_request_names_a_malformed_thinking_blocks_past_the_first_assistant_turn(local_model_cost_map):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_two_replayed_turns([_V_REPLAYED_THINKING], "abc"))

    assert _v_message(raised.value) == "Invalid type for 'messages[3].thinking_blocks': expected a list, got str"


@pytest.mark.parametrize(
    "earlier_turns",
    [
        pytest.param([{"role": "user", "content": "Hi", "thinking_blocks": "abc"}], id="user_turn_with_a_string"),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "thinking_blocks": ""},
                {"role": "user", "content": "Next"},
            ],
            id="assistant_turn_with_an_empty_string",
        ),
    ],
)
def test_chat_transform_request_names_the_assistant_turn_that_broke_translation(local_model_cost_map, earlier_turns):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                *earlier_turns,
                {"role": "assistant", "content": "Answer", "thinking_blocks": "abc"},
                {"role": "user", "content": "Go on"},
            ],
        )

    assert _v_message(raised.value) == (
        f"Invalid type for 'messages[{len(earlier_turns)}].thinking_blocks': expected a list, got str"
    )


def test_chat_transform_request_keeps_the_generic_400_when_thinking_blocks_are_not_the_cause(local_model_cost_map):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "tool_calls": 5},
                {"role": "user", "content": "Go on"},
            ],
        )

    assert raised.value.status_code == 400
    assert "thinking_blocks" not in _v_message(raised.value)


@pytest.mark.parametrize(
    ("content", "block", "got"),
    [
        pytest.param("Hello", {"type": 5}, "int", id="number_type_string_content"),
        pytest.param([{"type": "text", "text": "Hello"}], {"type": 5}, "int", id="number_type_list_content"),
        pytest.param("Hello", {"thinking": "x", "signature": "sig"}, "NoneType", id="missing_type_string_content"),
    ],
)
def test_chat_transform_request_names_a_thinking_block_whose_type_is_not_a_string(local_model_cost_map, content, block, got):
    # litellm's drop_params tail (the bad block dropped) is not ported: D6.
    messages: Final = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": content, "thinking_blocks": [block]},
        {"role": "user", "content": "Go on"},
    ]

    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert raised.value.status_code == 400
    assert _v_message(raised.value) == f"Invalid type for 'messages[1].thinking_blocks[0].type': expected a string, got {got}"


@pytest.mark.parametrize("make_blocks", _ITERATORS_HOLDING_A_BAD_BLOCK)
def test_chat_transform_request_names_a_bad_block_inside_an_iterator(local_model_cost_map, make_blocks):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _v_replayed_turn(make_blocks()))

    assert raised.value.status_code == 400
    assert _v_message(raised.value) == "Invalid type for 'messages[1].thinking_blocks[0]': expected an object, got str"


def test_chat_transform_request_never_blames_a_numeric_assistant_tool_call_id_for_an_earlier_failure(local_model_cost_map):
    with pytest.raises(exceptions.BadRequestError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                {"role": "user", "content": ["hi", "there"]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": 5, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "5", "content": "rain"},
            ],
        )

    assert raised.value.status_code == 400
    assert _v_message(raised.value).startswith("'str' object has no attribute 'get'")


@pytest.mark.parametrize("empty_role", [0, False])
def test_chat_transform_request_never_blames_an_empty_role_for_another_failure(local_model_cost_map, empty_role):
    list_part_type_after_an_empty_role: Final = [
        _V_ASK,
        {"role": empty_role, "content": "ok"},
        {"role": "user", "content": [{"type": ["text"], "text": "again"}]},
        {"role": "system", "content": "Be terse."},
    ]

    with pytest.raises(TypeError):
        _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, list_part_type_after_an_empty_role)


def test_chat_transform_request_names_no_field_for_a_failure_outside_roles_and_tool_call_ids(local_model_cost_map):
    list_part_type: Final = [
        _V_ASK,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": ["text"], "text": "again"}]},
        {"role": "system", "content": "Be terse."},
    ]

    with pytest.raises(TypeError):
        _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, list_part_type)


# ---- Corrections after the triage audit: tests first recorded not applicable.


def test_process_anthropic_headers_empty():
    result = a.process_anthropic_headers({})
    assert result == {}, "Expected empty dictionary for no input"


def test_process_anthropic_headers_with_all_headers():
    input_headers = httpx.Headers(
        {
            "anthropic-ratelimit-requests-limit": "100",
            "anthropic-ratelimit-requests-remaining": "90",
            "anthropic-ratelimit-tokens-limit": "10000",
            "anthropic-ratelimit-tokens-remaining": "9000",
            "other-header": "value",
        }
    )

    expected_output = {
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-requests": "90",
        "x-ratelimit-limit-tokens": "10000",
        "x-ratelimit-remaining-tokens": "9000",
        "llm_provider-anthropic-ratelimit-requests-limit": "100",
        "llm_provider-anthropic-ratelimit-requests-remaining": "90",
        "llm_provider-anthropic-ratelimit-tokens-limit": "10000",
        "llm_provider-anthropic-ratelimit-tokens-remaining": "9000",
        "llm_provider-other-header": "value",
    }

    result = a.process_anthropic_headers(input_headers)
    assert result == expected_output, "Unexpected output for all Anthropic headers"


def test_process_anthropic_headers_with_partial_headers():
    input_headers = httpx.Headers(
        {
            "anthropic-ratelimit-requests-limit": "100",
            "anthropic-ratelimit-tokens-remaining": "9000",
            "other-header": "value",
        }
    )

    expected_output = {
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-tokens": "9000",
        "llm_provider-anthropic-ratelimit-requests-limit": "100",
        "llm_provider-anthropic-ratelimit-tokens-remaining": "9000",
        "llm_provider-other-header": "value",
    }

    result = a.process_anthropic_headers(input_headers)
    assert result == expected_output, "Unexpected output for partial Anthropic headers"


def test_process_anthropic_headers_with_no_matching_headers():
    input_headers = httpx.Headers({"unrelated-header-1": "value1", "unrelated-header-2": "value2"})

    expected_output = {
        "llm_provider-unrelated-header-1": "value1",
        "llm_provider-unrelated-header-2": "value2",
    }

    result = a.process_anthropic_headers(input_headers)
    assert result == expected_output, "Unexpected output for non-matching headers"


def _max_output_rows(monkeypatch, rows):
    """Stands in for upstream's patched ``get_max_tokens``: test-owned map rows with these limits."""
    for name, limit in rows.items():
        monkeypatch.setitem(
            literllm.model_cost, name, {"litellm_provider": "anthropic", "mode": "chat", "max_output_tokens": limit}
        )


def test_get_max_tokens_for_model_claude_35(monkeypatch):
    _max_output_rows(monkeypatch, {"claude-3-5-sonnet-20241022": 8192})
    assert a._max_output_tokens("claude-3-5-sonnet-20241022") == 8192


def test_get_config_with_model_uses_dynamic_max_tokens(monkeypatch):
    """The default ``max_tokens`` on the wire follows each model's max output tokens."""
    _max_output_rows(
        monkeypatch,
        {"claude-3-sonnet-20240229": 4096, "claude-3-5-sonnet-20241022": 8192, "claude-3-7-sonnet-20250219": 64000},
    )
    assert body("claude-3-sonnet-20240229")["max_tokens"] == 4096
    assert body("claude-3-5-sonnet-20241022")["max_tokens"] == 8192
    assert body("claude-3-7-sonnet-20250219")["max_tokens"] == 64000


def test_transform_response_with_prefix_prompt():
    completion_response = {
        "id": "msg_01XrAv7gc5tQNDuoADra7vB4",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [{"type": "text", "text": " The grass is green."}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 610,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 51,
        },
    }
    # Upstream passes ``prefix_prompt`` straight in; litellm reads it from a trailing prefix turn.
    messages = [
        {"role": "user", "content": "What colour is grass?"},
        {"role": "assistant", "content": "You are a helpful assistant.", "prefix": True},
    ]

    result = a.chat_response("claude-sonnet-4-5-20250929", completion_response, messages=messages, params={})

    assert result is not None
    assert result.choices[0].message.content == "You are a helpful assistant. The grass is green."


def test_completion_sends_prefix_as_trailing_assistant_turn_and_prepends_it(wire):
    wire.reply(
        json={
            "id": "msg_prefix",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [{"type": "text", "text": " won the 2022 World Cup."}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 8},
        }
    )

    response = literllm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="test-key",
        api_base=wire.url,
        messages=[
            {"role": "user", "content": "Who won the World Cup in 2022?"},
            {"role": "assistant", "content": "Argentina", "prefix": True},
        ],
    )

    assert wire.requests[-1].json()["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Who won the World Cup in 2022?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Argentina"}]},
    ]
    assert response.choices[0].message.content == "Argentina won the 2022 World Cup."


def test_calculate_usage_aggregates_cache_creation_split_across_iterations():
    """Per-iteration 5m/1h cache_creation breakdowns aggregate, so 1h writes price at the 1h rate."""
    usage_object = {
        "input_tokens": 0,
        "output_tokens": 5,
        "iterations": [
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 3,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 10000},
            },
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 2,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 10000},
            },
        ],
    }

    usage = a._usage(usage_object, None)

    details = usage.prompt_tokens_details.cache_creation_token_details
    assert details is not None
    assert details.ephemeral_5m_input_tokens == 0
    assert details.ephemeral_1h_input_tokens == 20000
    assert usage.prompt_tokens_details.cache_creation_tokens == 20000

    info = literllm.model_cost["claude-opus-4-8"]
    rate_5m = info["cache_creation_input_token_cost"]
    rate_1h = info["cache_creation_input_token_cost_above_1hr"]
    assert rate_1h > rate_5m

    prompt_cost, _ = literllm.cost_per_token(model="claude-opus-4-8", custom_llm_provider="anthropic", usage_object=usage)
    assert prompt_cost == pytest.approx(20000 * rate_1h)
    assert prompt_cost != pytest.approx(20000 * rate_5m)


def test_calculate_usage_bills_undetailed_iteration_cache_writes_at_5m_rate():
    """Iteration writes without a breakdown still bill, at the default 5m rate."""
    usage_object = {
        "input_tokens": 0,
        "output_tokens": 5,
        "iterations": [
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 3,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 10000},
            },
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 2,
                "cache_creation_input_tokens": 7000,
                "cache_read_input_tokens": 0,
            },
        ],
    }

    usage = a._usage(usage_object, None)

    details = usage.prompt_tokens_details.cache_creation_token_details
    assert details is not None
    assert details.ephemeral_5m_input_tokens == 7000
    assert details.ephemeral_1h_input_tokens == 10000
    assert usage.prompt_tokens_details.cache_creation_tokens == 17000

    info = literllm.model_cost["claude-opus-4-8"]
    rate_5m = info["cache_creation_input_token_cost"]
    rate_1h = info["cache_creation_input_token_cost_above_1hr"]

    prompt_cost, _ = literllm.cost_per_token(model="claude-opus-4-8", custom_llm_provider="anthropic", usage_object=usage)
    assert prompt_cost == pytest.approx(7000 * rate_5m + 10000 * rate_1h)
    assert prompt_cost != pytest.approx(10000 * rate_1h)


def test_calculate_usage_sums_cache_tokens_across_compaction_iterations():
    usage = a._usage(
        {
            "input_tokens": 100,
            "output_tokens": 50,
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 500,
                    "output_tokens": 200,
                    "cache_creation_input_tokens": 50,
                    "cache_read_input_tokens": 17000,
                },
                {
                    "type": "message",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_creation_input_tokens": 10,
                    "cache_read_input_tokens": 20,
                },
            ],
        },
        None,
    )
    assert usage.prompt_tokens == 17680
    assert usage.completion_tokens == 250
    assert usage.prompt_tokens_details.cache_creation_tokens == 60
    assert usage.prompt_tokens_details.cached_tokens == 17020
