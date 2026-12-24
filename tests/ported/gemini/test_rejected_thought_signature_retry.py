"""The two cases where litellm sends exactly one request; literllm never resends."""

import asyncio
import base64

import pytest

import literllm
from literllm.providers.gemini import DUMMY_THOUGHT_SIGNATURE

MODEL = "gemini/gemini-3.8-flash"
HISTORY_WITH_FOREIGN_SIGNATURES = (
    {"role": "user", "content": "What is the weather in Paris?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        "provider_specific_fields": {"thought_signature": base64.b64encode(b"minted-by-vertex").decode()}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
    {"role": "assistant", "content": "It is 18C and sunny in Paris.",
     "provider_specific_fields": {"thought_signatures": [base64.b64encode(b"minted-by-vertex-for-text").decode()]}},
    {"role": "user", "content": "And in Berlin?"},
)
HISTORY_WITHOUT_SIGNATURES = (
    {"role": "user", "content": "What is the weather in Paris?"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
    {"role": "user", "content": "And in Berlin?"},
)
TOOLS = ({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},)
AI_STUDIO_REJECTION = "Corrupted thought signature."
UNRELATED_REJECTION = 'Invalid JSON payload received. Unknown name "foo".'


def _rejected(wire, message):
    wire.reply(status=400, json={"error": {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}})


def _complete(wire, messages, is_async, stream):
    kwargs = dict(model=MODEL, messages=list(messages), tools=list(TOOLS), stream=stream, api_key="unit-test-key", api_base=wire.url + "/v1beta")

    async def run_async():
        response = await literllm.acompletion(**kwargs)
        if stream:
            return [c async for c in response]
        return response

    if is_async:
        return asyncio.run(run_async())
    response = literllm.completion(**kwargs)
    return list(response) if stream else response


def _signatures_of(body):
    return [p["thoughtSignature"] for c in body["contents"] for p in c["parts"] if "thoughtSignature" in p]


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize("stream", [True, False])
def test_unrelated_400_is_raised_without_a_resend(wire, is_async, stream):
    _rejected(wire, UNRELATED_REJECTION)
    with pytest.raises(literllm.BadRequestError, match="Unknown name"):
        _complete(wire, HISTORY_WITH_FOREIGN_SIGNATURES, is_async, stream)
    assert len(wire.requests) == 1


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize("stream", [True, False])
def test_signature_400_on_a_history_carrying_only_the_placeholder_is_raised_without_a_resend(wire, is_async, stream):
    _rejected(wire, AI_STUDIO_REJECTION)
    with pytest.raises(literllm.BadRequestError, match="thought signature"):
        _complete(wire, HISTORY_WITHOUT_SIGNATURES, is_async, stream)
    assert len(wire.requests) == 1
    assert set(_signatures_of(wire.requests[0].json())) <= {DUMMY_THOUGHT_SIGNATURE}
