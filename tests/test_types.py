from literllm import ModelResponse, Usage


def test_model_response_from_dicts():
    r = ModelResponse(
        choices=[{"finish_reason": "length", "index": 0, "message": {"content": "x", "role": "assistant"}}],
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )
    assert r.choices[0].finish_reason == "length"
    assert r["choices"][0]["message"]["content"] == "x"
    assert r.choices[0].message.get("reasoning_content") is None
    assert "reasoning_content" not in r.choices[0].message
    assert r.usage.total_tokens == 5
    assert r._hidden_params["response_cost"] is None
    dumped = r.model_dump()
    assert dumped["choices"][0]["message"] == {
        "content": "x",
        "role": "assistant",
        "tool_calls": None,
        "function_call": None,
        "provider_specific_fields": None,
    }
    assert "_hidden_params" not in dumped


def test_tool_call_arguments_and_ids():
    r = ModelResponse(
        choices=[{"message": {"tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]}}],
    )
    tc = r.choices[0].message.tool_calls[0]
    assert tc.function.arguments == '{"a": 1}'
    assert tc.id.startswith("call_")
    assert tc.type == "function"


def test_usage_folds_anthropic_cache_and_reasoning():
    u = Usage(
        prompt_tokens=100,
        completion_tokens=40,
        total_tokens=140,
        reasoning_tokens=10,
        cache_read_input_tokens=30,
        cache_creation_input_tokens=5,
    )
    assert u.prompt_tokens_details.cached_tokens == 30
    assert u.prompt_tokens_details.cache_write_tokens == 5
    assert u.completion_tokens_details.reasoning_tokens == 10
    assert u.completion_tokens_details.text_tokens == 30
    assert u._cache_read_input_tokens == 30
    assert u.get("server_tool_use") is None
