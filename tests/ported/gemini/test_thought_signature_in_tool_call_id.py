"""litellm's ``encode_tool_call_id_with_signature``/``get_thought_signature_from_tool``/
``convert_to_gemini_tool_call_invoke``/``_transform_parts`` are literllm's tool-call id
suffix, ``_thought_signature_of``, ``_tool_call_parts`` and ``_tool_calls``. literllm
always embeds the signature in the id (litellm's default)."""

import base64
import json
import re
from itertools import chain

import pytest

import literllm
from literllm.providers.gemini import (
    DUMMY_THOUGHT_SIGNATURE,
    THOUGHT_SIGNATURE_SEPARATOR,
    _thought_signature_of,
    _tool_call_parts,
    _tool_calls,
)

SIG = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"


def encode_tool_call_id_with_signature(base_id, signature):
    return f"{base_id}{THOUGHT_SIGNATURE_SEPARATOR}{signature}" if signature else base_id


def _transform(parts):
    calls, _ = _tool_calls(parts, 0)
    return calls


def _invoke(message, model="gemini-2.5-flash"):
    return _tool_call_parts(message, model, False)


def test_encode_decode_tool_call_id_with_signature():
    base_id = "call_abc123"
    encoded_id = _transform([{"functionCall": {"name": "get_current_temperature", "args": {"location": "Paris"}, "id": base_id}, "thoughtSignature": SIG}])[0]["id"]
    assert THOUGHT_SIGNATURE_SEPARATOR in encoded_id
    assert encoded_id.startswith(base_id)
    tool = {"id": encoded_id, "type": "function", "function": {"name": "get_current_temperature", "arguments": '{"location": "Paris"}'}}
    assert _thought_signature_of(tool) == SIG
    assert encoded_id.split(THOUGHT_SIGNATURE_SEPARATOR)[0] == base_id


def test_encode_tool_call_id_without_signature():
    base_id = "call_abc123def456"
    encoded_id = _transform([{"functionCall": {"name": "f", "args": {}, "id": base_id}}])[0]["id"]
    assert encoded_id == base_id
    assert THOUGHT_SIGNATURE_SEPARATOR not in encoded_id
    assert _thought_signature_of({"id": base_id, "type": "function"}) is None


@pytest.mark.parametrize("enable_preview_features", [True, False])
def test_tool_call_id_includes_signature_in_response(enable_preview_features):
    tools = _transform([{"functionCall": {"name": "get_current_temperature", "args": {"location": "Paris"}}, "thoughtSignature": SIG}])
    assert len(tools) == 1
    assert tools[0]["provider_specific_fields"]["thought_signature"] == SIG
    assert THOUGHT_SIGNATURE_SEPARATOR in tools[0]["id"]
    assert _thought_signature_of({"id": tools[0]["id"], "type": "function"}) == SIG


def test_get_thought_signature_backward_compatibility():
    tool = {
        "id": "call_abc123",
        "type": "function",
        "function": {"name": "get_current_temperature", "arguments": '{"location": "Paris"}'},
        "provider_specific_fields": {"thought_signature": SIG},
    }
    assert _thought_signature_of(tool) == SIG


def test_get_thought_signature_prioritizes_provider_fields():
    tool = {
        "id": encode_tool_call_id_with_signature("call_abc123", "signature_from_id"),
        "type": "function",
        "function": {"name": "get_current_temperature", "arguments": '{"location": "Paris"}'},
        "provider_specific_fields": {"thought_signature": "signature_from_fields"},
    }
    assert _thought_signature_of(tool) == "signature_from_fields"


def test_convert_to_gemini_with_embedded_signature():
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": encode_tool_call_id_with_signature("call_abc123", SIG), "type": "function", "function": {"name": "get_current_temperature", "arguments": '{"location": "Paris"}'}}],
    }
    parts = _invoke(message)
    assert len(parts) == 1
    assert "function_call" in parts[0]
    assert parts[0]["thoughtSignature"] == SIG


@pytest.mark.parametrize("enable_preview_features", [True, False])
def test_openai_client_e2e_flow(enable_preview_features):
    tools = _transform([{"functionCall": {"name": "get_current_temperature", "args": {"location": "Paris"}}, "thoughtSignature": SIG}])
    tool_call_id = tools[0]["id"]
    assert THOUGHT_SIGNATURE_SEPARATOR in tool_call_id
    message = {"role": "assistant", "content": "", "tool_calls": [{"id": tool_call_id, "type": "function", "function": {"name": "get_current_temperature", "arguments": '{"location": "Paris"}'}}]}
    parts = _invoke(message)
    assert len(parts) == 1
    assert parts[0]["thoughtSignature"] == SIG


@pytest.mark.parametrize("enable_preview_features", [True, False])
def test_parallel_tool_calls_with_signatures(enable_preview_features):
    signature1 = "c2lnbmF0dXJlX2Zvcl9maXJzdF9jYWxs"
    tools = _transform(
        [
            {"functionCall": {"name": "get_temperature", "args": {"location": "Paris"}}, "thoughtSignature": signature1},
            {"functionCall": {"name": "get_temperature", "args": {"location": "London"}}},
        ]
    )
    assert len(tools) == 2
    assert tools[0]["provider_specific_fields"]["thought_signature"] == signature1
    assert THOUGHT_SIGNATURE_SEPARATOR in tools[0]["id"]
    assert _thought_signature_of({"id": tools[0]["id"], "type": "function"}) == signature1
    assert THOUGHT_SIGNATURE_SEPARATOR not in tools[1]["id"]
    assert _thought_signature_of({"id": tools[1]["id"], "type": "function"}) is None


SIGNATURE_WITH_PLUS_SLASH_AND_PADDING = base64.b64encode(b"\xfb\xef\xff thought signature\xfb\xff").decode()
SIGNATURE_THAT_DECODES_WITHOUT_ITS_PLUS_SLASH_AND_PADDING = base64.b64encode(b"\xfb\xef\xff thought signatur\xff\xfe").decode()


def _replayed_signature(signature, model):
    parts = _invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": encode_tool_call_id_with_signature("call_1", signature), "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}],
        },
        model=model,
    )
    return parts[0].get("thoughtSignature")


@pytest.mark.parametrize(
    "mangled_signature",
    [
        re.sub(r"[+/=]", "", SIGNATURE_WITH_PLUS_SLASH_AND_PADDING),
        re.sub(r"[+/=]", "_", SIGNATURE_THAT_DECODES_WITHOUT_ITS_PLUS_SLASH_AND_PADDING),
    ],
    ids=["stripped", "replaced"],
)
def test_client_mangled_signature_in_tool_call_id_is_not_replayed(mangled_signature):
    assert _replayed_signature(mangled_signature, "gemini-3.8-flash") == DUMMY_THOUGHT_SIGNATURE
    assert _replayed_signature(mangled_signature, "gemini-2.5-flash") is None


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-2.5-flash"])
def test_intact_signature_in_tool_call_id_is_replayed_byte_for_byte(model):
    assert _replayed_signature(SIGNATURE_WITH_PLUS_SLASH_AND_PADDING, model) == SIGNATURE_WITH_PLUS_SLASH_AND_PADDING


LONG_SIGNATURE = "Ab+/" * 200
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
USER_TURN = {"role": "user", "content": "What is the weather in Paris?"}
_USAGE = {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12}


def _gemini_body():
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": LONG_SIGNATURE}]}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": _USAGE,
    }


def _gemini_answer():
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Sunny"}]}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1, "totalTokenCount": 10},
    }


def _complete(wire, **kw):
    return literllm.completion(model="gemini/gemini-3.5-flash", api_key="test-gemini-key", api_base=wire.url + "/v1beta", **kw)


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call_id_carries_thought_signature_by_default(wire, stream):
    if stream:
        wire.reply(sse=[json.dumps(_gemini_body())])
    else:
        wire.reply(json=_gemini_body())
    response = _complete(wire, messages=[USER_TURN], tools=[WEATHER_TOOL], stream=stream)
    calls = chain.from_iterable(c.choices[0].delta.tool_calls or () for c in response) if stream else response.choices[0].message.tool_calls
    ids = [c["id"] for c in calls if c["id"]]
    assert len(ids) == 1
    assert _thought_signature_of({"id": ids[0]}) == LONG_SIGNATURE


def test_tool_result_with_bare_id_matches_call_whose_id_the_client_re_signed(wire):
    bare_id = "call_601401"
    wire.reply(json=_gemini_answer())
    _complete(
        wire,
        messages=[
            USER_TURN,
            {"role": "assistant", "content": None, "tool_calls": [{"id": encode_tool_call_id_with_signature(bare_id, LONG_SIGNATURE), "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            {"role": "tool", "tool_call_id": bare_id, "content": '{"temp_c": 21}'},
        ],
        tools=[WEATHER_TOOL],
    )
    parts = list(chain.from_iterable(turn["parts"] for turn in wire.requests[-1].json()["contents"]))
    assert [p["thoughtSignature"] for p in parts if "function_call" in p] == [LONG_SIGNATURE]
    assert [p["function_response"]["name"] for p in parts if "function_response" in p] == ["get_weather"]


TIME_TOOL = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}


@pytest.mark.parametrize("tool_call_ids", [("call_1__thought__S1", "call_1__thought__S2"), ("__thought__S1", "__thought__S2")])
def test_tool_results_keep_their_own_names_when_tool_call_ids_share_a_prefix(wire, tool_call_ids):
    called = (("get_weather", tool_call_ids[0]), ("get_time", tool_call_ids[1]))
    wire.reply(json=_gemini_answer())
    _complete(
        wire,
        messages=[
            USER_TURN,
            {"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function", "function": {"name": n, "arguments": '{"city": "Paris"}'}} for n, cid in called]},
            *({"role": "tool", "tool_call_id": cid, "content": f'{{"{n}": 1}}'} for n, cid in called),
        ],
        tools=[WEATHER_TOOL, TIME_TOOL],
    )
    parts = chain.from_iterable(turn["parts"] for turn in wire.requests[-1].json()["contents"])
    assert [p["function_response"]["name"] for p in parts if "function_response" in p] == ["get_weather", "get_time"]
