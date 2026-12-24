"""Ported from litellm 1.113.3 tests/unit/llms/openai/test_o_series_transformation.py.

Only the ``openai`` route is kept (D1); ``drop_params``, ``allowed_openai_params`` and
deployment ``model_info`` are not literllm keywords (D6), so only the refusing side
of the level-gate tests is ported.
"""

import asyncio
import copy

import pytest

import literllm
from literllm import ModelResponse
from literllm._models import model_cost
from literllm.providers import openai

OPENAI = "https://api.openai.com/v1"
REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "o1",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _request(model, params, messages=None):
    return openai.chat_request(
        model,
        messages or [{"role": "user", "content": "Hi"}],
        params,
        api_key="test-key",
        api_base=OPENAI,
        stream=False,
    )


@pytest.mark.parametrize(
    "model_name,expected",
    [
        ("o1", True),
        ("o3", True),
        ("o4-mini", True),
        ("o3-mini", True),
        ("openai/o1", True),
        ("openai/o3", True),
        ("openai/o4-mini", True),
        ("openai/o3-mini", True),
        ("gpt-4", False),
        ("gpt-3.5-turbo", False),
        ("claude-3-opus", False),
        ("openai/gpt-4", False),
        ("openai/gpt-3.5-turbo", False),
        ("anthropic/claude-3-opus", False),
        ("o", False),
        ("o5", False),
        ("o1-", False),
        ("o3_", False),
    ],
)
def test_is_model_o_series_model(model_name: str, expected: bool):
    assert openai._is_o_series(model_name) == expected


@pytest.mark.parametrize("model", ["o1"])
def test_o1_handle_system_role(wire, model):
    wire.reply(json=REPLY)
    asyncio.run(
        literllm.acompletion(
            model=model,
            max_tokens=10,
            messages=[{"role": "system", "content": "Be a good bot!"}],
            api_key="test-key",
            api_base=wire.url + "/v1",
        )
    )
    assert len(wire.requests) == 1
    body = wire.requests[0].json()
    assert body["model"] == model
    assert body["max_completion_tokens"] == 10
    if model_cost()[model].get("supports_system_messages") is True:
        assert body["messages"] == [{"role": "system", "content": "Be a good bot!"}]
    else:
        assert body["messages"] == [{"role": "user", "content": "Be a good bot!"}]


@pytest.mark.parametrize("model, expected_tool_calling_support", [("o1", True)])
def test_o1_handle_tool_calling_optional_params(model, expected_tool_calling_support):
    assert expected_tool_calling_support == ("tools" in openai.supported_params(model))


@pytest.mark.parametrize("model", ["gpt-4", "gpt-4-0613"])
def test_o1_max_completion_tokens(wire, model: str):
    wire.reply(json={**REPLY, "model": model})
    asyncio.run(
        literllm.acompletion(
            model=model,
            max_completion_tokens=10,
            messages=[{"role": "user", "content": "Hello!"}],
            api_key="test-key",
            api_base=wire.url + "/v1",
        )
    )
    assert len(wire.requests) == 1
    body = wire.requests[0].json()
    assert body["model"] == model
    assert body["max_completion_tokens"] == 10
    assert body["messages"] == [{"role": "user", "content": "Hello!"}]


def test_litellm_responses():
    from literllm.types import CompletionTokensDetails

    response = ModelResponse(
        usage={
            "completion_tokens": 436,
            "prompt_tokens": 14,
            "total_tokens": 450,
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
    )
    assert isinstance(response.usage.completion_tokens_details, CompletionTokensDetails)


def test_translate_developer_role_keeps_developer_messages_untouched() -> None:
    # literllm takes the o-series path only for catalogue o-series names, so o3 stands in
    # for litellm's directly constructed OpenAIOSeriesConfig.
    messages = [
        {"role": "developer", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    assert _request("o3", {}, messages).json["messages"] == messages


def test_o_series_request_turns_system_into_user_without_touching_the_callers_messages(monkeypatch) -> None:
    model = "o-series-test-model-without-system-role"
    monkeypatch.setitem(
        model_cost(), model, {"litellm_provider": "openai", "mode": "chat", "supports_system_messages": False}
    )
    messages = [{"role": "system", "content": "Be terse"}, {"role": "user", "content": "Hi"}]
    before = copy.deepcopy(messages)
    out = openai._o_series_roles(model, messages)
    assert [m["role"] for m in out] == ["user", "user"]
    assert messages == before


def _o3_row_with(flags):
    return {
        **{
            k: v
            for k, v in model_cost()["o3"].items()
            if not (k.startswith("supports_") and k.endswith("_reasoning_effort"))
        },
        **flags,
    }


@pytest.mark.parametrize(
    ("flags", "level", "forwarded"),
    [
        ({}, "minimal", True),
        ({"supports_minimal_reasoning_effort": False}, "minimal", False),
        ({"supports_minimal_reasoning_effort": True}, "minimal", True),
        ({"supports_none_reasoning_effort": False}, "none", False),
        ({"supports_minimal_reasoning_effort": False}, "low", True),
        ({"supports_xhigh_reasoning_effort": False}, "xhigh", False),
        ({}, "xhigh", True),
    ],
)
def test_the_o_series_row_flags_alone_decide_whether_a_chat_level_is_forwarded(monkeypatch, flags, level, forwarded):
    monkeypatch.setitem(model_cost(), "o3", _o3_row_with(flags))
    if forwarded:
        body = _request("o3", {"reasoning_effort": level, "max_tokens": 10}).json
        assert body["reasoning_effort"] == level
        assert body["max_completion_tokens"] == 10
    else:
        with pytest.raises(literllm.UnsupportedParamsError, match=f"reasoning_effort={level} is not supported"):
            _request("o3", {"reasoning_effort": level})


@pytest.mark.parametrize("model", ["o3", "o3-2025-04-16"])
def test_o3_rows_turn_minimal_and_none_off(model: str):
    row = literllm.model_cost[model]
    assert row["supports_minimal_reasoning_effort"] is False
    assert row["supports_none_reasoning_effort"] is False


def test_o3_chat_request_refuses_minimal_without_drop_params(wire):
    with pytest.raises(literllm.UnsupportedParamsError, match="reasoning_effort=minimal is not supported") as refusal:
        literllm.completion(
            model="openai/o3",
            messages=[{"role": "user", "content": "Hi"}],
            reasoning_effort="minimal",
            api_key="test-key",
            api_base=wire.url + "/v1",
        )
    assert (refusal.value.status_code, refusal.value.param, refusal.value.code) == (
        400,
        "reasoning_effort",
        "unsupported_value",
    )
    assert wire.requests == []
