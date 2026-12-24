"""Ported from litellm tests/unit/llms/anthropic/chat/test_anthropic_chat_handler.py.

``ModelResponseIterator.chunk_parser(event)`` is ``ChatStream.parse(event)``; a
call through ``completion`` runs against the ``wire`` fixture instead of respx
or a mock transport.
"""

import asyncio
import json

import pytest

import literllm
from literllm import stream_chunk_builder
from literllm.providers import _anthropic_envelope as envelope
from literllm.providers.anthropic import RESPONSE_FORMAT_TOOL_NAME, ChatStream, _convert_messages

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


def _iterator(json_mode=False, schema=None, model="claude-sonnet-4-6"):
    stream = ChatStream(model, messages=[], params={})
    stream.json_mode = json_mode
    stream.response_format_schema = None if schema is None else envelope.schema_of(schema)
    return stream


def _sse(*events, named=True) -> bytes:
    return "".join(
        (f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events
    ).encode()


def _reply_stream(wire, body: bytes):
    wire.reply(headers={"content-type": "text/event-stream"}, body=body)


def _base(wire):
    return wire.url


def _streamed_text(chunks) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)


def _pt(messages, model):
    return _convert_messages(model, messages)[1]


def _anthropic_message(text="Hello", model="claude-sonnet-5-5", **extra):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        **extra,
    }


def test_anthropic_tool_history_without_tools_injects_a_dummy_tool(wire):
    wire.reply(
        json={
            "id": "msg_tool_history",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5-20251001",
            "content": [{"type": "text", "text": "San Francisco is 72 degrees"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 4, "output_tokens": 6},
        }
    )
    response = literllm.completion(
        model="anthropic/claude-haiku-4-5-20251001",
        messages=[
            {"role": "user", "content": "What's the weather like in San Francisco?"},
            {
                "role": "assistant",
                "content": "Here are the current weather conditions",
                "tool_calls": [
                    {
                        "id": "tooluse_weather",
                        "type": "function",
                        "function": {
                            "name": "get_current_weather",
                            "arguments": '{"location": "San Francisco, CA", "unit": "fahrenheit"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tooluse_weather", "name": "get_current_weather", "content": '{"temperature": "72"}'},
        ],
        api_key="anthropic-test-key",
        api_base=_base(wire),
        max_tokens=32,
    )
    request_body = wire.requests[-1].json()
    assert request_body["tools"] == [
        {
            "name": "dummy_tool",
            "input_schema": {"type": "object", "properties": {}},
            "type": "custom",
            "description": "This is a dummy tool call",
        }
    ]
    assert request_body["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Here are the current weather conditions"},
                {
                    "type": "tool_use",
                    "id": "tooluse_weather",
                    "name": "get_current_weather",
                    "input": {"location": "San Francisco, CA", "unit": "fahrenheit"},
                },
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tooluse_weather", "content": '{"temperature": "72"}'}],
        },
    ]
    assert response.choices[0].message.content == "San Francisco is 72 degrees"


def test_anthropic_tool_call_error_is_mapped_from_the_provider_response(wire):
    wire.reply(status=400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "tool input is invalid"}})
    with pytest.raises(literllm.BadRequestError) as exc_info:
        literllm.completion(
            model="anthropic/claude-3-5-haiku-20241022",
            messages=[{"role": "user", "content": "call the tool"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "lookup", "description": "look up a value", "parameters": {"type": "object", "properties": {}}},
                }
            ],
            api_key="anthropic-test-key",
            api_base=_base(wire),
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.llm_provider == "anthropic"
    assert "tool input is invalid" in str(exc_info.value)
    assert len(wire.requests) == 1


def test_redacted_thinking_content_block_delta():
    chunk = {
        "type": "content_block_start",
        "index": 58,
        "content_block": {"type": "redacted_thinking", "data": "EuoBCoYBGAIiQJ/SxkPAgqxhKok29YrpJHRUJ0OT8ahCHKAwyhmRuUhtdmDX9"},
    }
    model_response = _iterator().parse(chunk)
    assert model_response.choices[0].delta.thinking_blocks is not None
    assert len(model_response.choices[0].delta.thinking_blocks) == 1
    assert model_response.choices[0].delta.thinking_blocks[0]["type"] == "redacted_thinking"
    assert model_response.choices[0].delta.provider_specific_fields is not None
    assert "thinking_blocks" in model_response.choices[0].delta.provider_specific_fields


def _thinking_events(signed=True, stop=False):
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 1. "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 2."}},
    ]
    if signed:
        events.append({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-final"}})
    if stop:
        events.append({"type": "content_block_stop", "index": 0})
    return events


def _reasoning_and_blocks(parsed):
    reasoning = "".join(getattr(c.choices[0].delta, "reasoning_content", None) or "" for c in parsed)
    blocks = tuple(b for c in parsed for b in (getattr(c.choices[0].delta, "thinking_blocks", None) or []))
    return reasoning, blocks


def test_streaming_thinking_blocks_are_replayable_after_signature_delta():
    it = _iterator()
    parsed = [it.parse(e) for e in _thinking_events()]
    reasoning_content, thinking_blocks = _reasoning_and_blocks(parsed)
    expected_delta_blocks = (
        {"type": "thinking", "thinking": "Step 1. ", "index": 0},
        {"type": "thinking", "thinking": "Step 2.", "index": 0},
    )
    expected_signature_block = {"type": "thinking", "thinking": "", "signature": "sig-final", "index": 0}
    assert reasoning_content == "Step 1. Step 2."
    assert thinking_blocks == (*expected_delta_blocks, expected_signature_block)
    assert "".join(b.get("thinking") or "" for b in thinking_blocks) == reasoning_content
    assert parsed[1].choices[0].delta.provider_specific_fields == {"thinking_blocks": [expected_delta_blocks[0]]}
    assert parsed[-1].choices[0].delta.provider_specific_fields == {"thinking_blocks": [expected_signature_block]}


def _stream_through_feed(model, events, params=None):
    stream = ChatStream(model, messages=[], params=params or {})
    chunks = []
    for line in _sse(*events).decode().split("\n"):
        chunks += stream.feed(line)
    return chunks + stream.finish()


def test_streamed_signed_thinking_round_trips_to_the_next_turn_once():
    thinking_parts = ("Paris needs both tools. ", "Call weather first.")
    thinking_text = "".join(thinking_parts)
    events = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_paris",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 20, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking_parts[0]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking_parts[1]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-paris"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_paris", "name": "get_weather", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 30}},
        {"type": "message_stop"},
    )
    user_message = {"role": "user", "content": "What's the weather in Paris?"}
    streamed = stream_chunk_builder(chunks=_stream_through_feed("claude-sonnet-4-5", events), messages=[user_message])
    assistant = streamed.choices[0].message
    assert assistant.reasoning_content == thinking_text
    assert assistant.thinking_blocks == [{"type": "thinking", "thinking": thinking_text, "signature": "sig-paris"}]
    assert [call.id for call in assistant.tool_calls] == ["toolu_paris"]
    saved_history = json.loads(
        json.dumps([user_message, assistant.model_dump(), {"role": "tool", "tool_call_id": "toolu_paris", "content": "22C and sunny"}])
    )
    replayed = _pt(saved_history, "claude-sonnet-4-5")
    assert replayed[1]["content"][0] == {"type": "thinking", "thinking": thinking_text, "signature": "sig-paris"}
    assert [b["id"] for b in replayed[1]["content"] if b["type"] == "tool_use"] == ["toolu_paris"]
    assert replayed[2]["content"][0]["type"] == "tool_result"


def test_streaming_unsigned_thinking_deltas_keep_reasoning_content():
    it = _iterator()
    reasoning, blocks = _reasoning_and_blocks([it.parse(e) for e in _thinking_events(signed=False, stop=True)])
    assert reasoning == "Step 1. Step 2."
    assert blocks == ({"type": "thinking", "thinking": "Step 1. ", "index": 0}, {"type": "thinking", "thinking": "Step 2.", "index": 0})


def test_streaming_truncated_thinking_deltas_keep_reasoning_content():
    it = _iterator()
    reasoning, blocks = _reasoning_and_blocks([it.parse(e) for e in _thinking_events(signed=False)])
    assert reasoning == "Step 1. Step 2."
    assert blocks == ({"type": "thinking", "thinking": "Step 1. ", "index": 0}, {"type": "thinking", "thinking": "Step 2.", "index": 0})


def _tool_chunk(id, name, arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}, "index": 0}


def test_handle_json_mode_chunk_response_format_tool():
    it = _iterator(json_mode=True)
    text, tool_use = it._handle_json_mode_chunk(
        "", _tool_chunk("tool_123", RESPONSE_FORMAT_TOOL_NAME, '{"question": "What is the weather?", "answer": "It is sunny"}')
    )
    assert text == '{"question": "What is the weather?", "answer": "It is sunny"}'
    assert tool_use is None


def test_handle_json_mode_chunk_regular_tool():
    it = _iterator(json_mode=True)
    text, tool_use = it._handle_json_mode_chunk("", _tool_chunk("tool_456", "get_weather", '{"location": "San Francisco, CA"}'))
    assert text == ""
    assert tool_use is not None
    assert tool_use["function"]["name"] == "get_weather"


def test_handle_json_mode_chunk_streaming_response_format_tool():
    it = _iterator(json_mode=True)
    text1, tool_use1 = it._handle_json_mode_chunk("", _tool_chunk("tool_123", RESPONSE_FORMAT_TOOL_NAME, ""))
    text2, tool_use2 = it._handle_json_mode_chunk("", _tool_chunk(None, None, '{"question": "What is the weather?"'))
    text3, tool_use3 = it._handle_json_mode_chunk("", _tool_chunk(None, None, ', "answer": "It is sunny"}'))
    assert text1 == ""
    assert tool_use1 is None
    assert text2 == '{"question": "What is the weather?"'
    assert tool_use2 is None
    assert text3 == ', "answer": "It is sunny"}'
    assert tool_use3 is None


def test_handle_json_mode_chunk_streaming_regular_tool():
    it = _iterator(json_mode=True)
    text1, tool_use1 = it._handle_json_mode_chunk("", _tool_chunk("tool_456", "get_weather", ""))
    text2, tool_use2 = it._handle_json_mode_chunk("", _tool_chunk(None, None, '{"location": "San Francisco, CA"}'))
    assert text1 == ""
    assert tool_use1 is not None
    assert tool_use1["function"]["name"] == "get_weather"
    assert text2 == ""
    assert tool_use2 is not None
    assert tool_use2["function"]["arguments"] == '{"location": "San Francisco, CA"}'


_MESSAGE_DELTA_TOOL_USE = {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 10}}


def test_response_format_tool_finish_reason():
    it = _iterator(json_mode=True)
    it._handle_json_mode_chunk("", _tool_chunk("tool_123", RESPONSE_FORMAT_TOOL_NAME, '{"answer": "test"}'))
    model_response = it.parse(_MESSAGE_DELTA_TOOL_USE)
    assert it.converted_response_format_tool is True
    assert model_response.choices[0].finish_reason == "stop"


def test_regular_tool_finish_reason():
    it = _iterator(json_mode=True)
    it._handle_json_mode_chunk("", _tool_chunk("tool_456", "get_weather", '{"location": "San Francisco, CA"}'))
    model_response = it.parse(_MESSAGE_DELTA_TOOL_USE)
    assert it.converted_response_format_tool is False
    assert model_response.choices[0].finish_reason == "tool_calls"


_MESSAGE_START = {
    "type": "message_start",
    "message": {"id": "msg_123", "type": "message", "role": "assistant", "content": [], "usage": {"input_tokens": 10, "output_tokens": 1}},
}


def _all_index_zero(events):
    it = _iterator()
    for e in events:
        parsed = it.parse(e)
        if parsed.choices:
            assert parsed.choices[0].index == 0


def test_text_only_streaming_has_index_zero():
    _all_index_zero(
        [
            _MESSAGE_START,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        ]
    )


_CALL_ME_TOOL = {
    "type": "function",
    "function": {
        "name": "call_me_please",
        "parameters": {"type": "object", "properties": {"a_number": {"type": "string"}}, "required": ["a_number"]},
    },
}


def test_streamed_completion_sets_assistant_role_on_exactly_one_chunk(wire):
    _reply_stream(
        wire,
        _sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_role_once",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [],
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "I will call the tool."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_role_once", "name": "call_me_please", "input": {}}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"a_number": "sixty-five thousand"}'}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
            {"type": "message_stop"},
        ),
    )
    response = literllm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="mock_api_key",
        api_base=_base(wire),
        messages=[{"role": "user", "content": "Call the tool and say what you are doing first."}],
        tools=[_CALL_ME_TOOL],
        stream=True,
    )
    roles = tuple(getattr(c.choices[0].delta, "role", None) for c in response if c.choices)
    assert tuple(r for r in roles if r is not None) == ("assistant",)
    assert roles[0] == "assistant"


def test_streaming_citation_delta_is_provider_specific():
    citation = {
        "type": "char_location",
        "cited_text": "The grass is green.",
        "document_index": 0,
        "document_title": "My Document",
        "start_char_index": 0,
        "end_char_index": 19,
    }
    parsed = _iterator().parse({"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": citation}})
    assert parsed.choices[0].delta.provider_specific_fields == {"citation": citation}


def test_message_delta_without_usage_returns_chunk_with_no_usage():
    model_response = _iterator().parse({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}})
    assert model_response.choices[0].finish_reason == "stop"
    assert getattr(model_response, "usage", None) is None


def _collect(sync_mode, **kwargs):
    if sync_mode:
        return tuple(literllm.completion(**kwargs))

    async def collect():
        return tuple([c async for c in await literllm.acompletion(**kwargs)])

    return asyncio.run(collect())


@pytest.mark.parametrize("sync_mode", [True, False])
def test_anthropic_stream_options_return_usage_after_the_finish_chunk(wire, sync_mode):
    _reply_stream(
        wire,
        _sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream_options",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [],
                    "usage": {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": 12, "cache_creation_input_tokens": 4},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Blue sky."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ),
    )
    chunks = _collect(
        sync_mode,
        model="anthropic/claude-sonnet-4-6",
        api_key="test-key",
        api_base=_base(wire),
        messages=[{"role": "user", "content": "Describe the weather"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    finish_indices = tuple(i for i, c in enumerate(chunks) if c.choices and c.choices[0].finish_reason is not None)
    finish_reasons = tuple(c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason is not None)
    usage_indices = tuple(i for i, c in enumerate(chunks) if getattr(c, "usage", None) is not None)
    usage = chunks[usage_indices[0]].usage
    assert _streamed_text(chunks) == "Blue sky."
    assert finish_reasons == ("stop",)
    assert finish_indices == (len(chunks) - 2,)
    assert usage_indices == (len(chunks) - 1,)
    assert usage.prompt_tokens == 19
    assert usage.completion_tokens == 2
    assert usage.total_tokens == 21
    assert usage.cache_read_input_tokens == 12
    assert usage.cache_creation_input_tokens == 4
    assert wire.requests[0].json()["stream"] is True


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "non_object_frame",
    [
        "data: 5\n\n",
        "event: ping\ndata: null\n\n",
        "data: [1]\n\n",
        "data: " + '{"a": ' * 100_000 + "1" + "}" * 100_000 + "\n\n",
        'event: ping\ndata: {"type": "ping", "n": ' + "9" * 5000 + "}\n\n",
        "data: " + "9" * 5000 + "\n\n",
    ],
    ids=["number", "null", "array", "deep-object", "huge-number-in-object", "huge-number"],
)
@pytest.mark.parametrize("split_block_start", [False, True], ids=["whole-frames", "after-a-split-frame"])
def test_anthropic_chat_stream_skips_a_data_line_it_cannot_read_as_an_object(wire, sync_mode, non_object_frame, split_block_start):
    events = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_non_object",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Blue sky."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )
    frames = tuple(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    block_start = (
        'event: content_block_start\ndata: {"type": "content_block_start", "index": 0,\n'
        'data: "content_block": {"type": "text", "text": ""}}\n\n'
        if split_block_start
        else frames[1]
    )
    _reply_stream(wire, "".join((frames[0], block_start, non_object_frame, *frames[2:])).encode())
    chunks = _collect(
        sync_mode,
        model="anthropic/claude-sonnet-5-5",
        api_key="test-key",
        api_base=_base(wire),
        messages=[{"role": "user", "content": "Describe the weather"}],
        stream=True,
    )
    assert _streamed_text(chunks) == "Blue sky."
    assert chunks[-1].choices[0].finish_reason == "stop"


_SNOOZE_TOOL = {"type": "function", "function": {"name": "snooze", "parameters": {"type": "object", "properties": {}, "required": []}}}


def _stream_one_anthropic_tool_use(wire, content_block):
    _reply_stream(
        wire,
        _sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_snooze",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [],
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": content_block},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 9}},
            {"type": "message_stop"},
        ),
    )
    chunks = tuple(
        literllm.completion(
            model="anthropic/claude-sonnet-4-6",
            api_key="test-key",
            api_base=_base(wire),
            messages=[{"role": "user", "content": "Hit the snooze button."}],
            tools=[_SNOOZE_TOOL],
            stream=True,
        )
    )
    return tuple(c.choices[0].delta.tool_calls[0] for c in chunks if c.choices and c.choices[0].delta.tool_calls)


def _tc(call, key):
    return call[key] if isinstance(call, dict) else getattr(call, key)


def test_anthropic_stream_no_argument_tool_call_streams_an_empty_json_object(wire):
    tool_calls = _stream_one_anthropic_tool_use(wire, {"type": "tool_use", "id": "toolu_snooze", "name": "snooze", "input": {}})
    assert tuple(_tc(t, "id") for t in tool_calls if _tc(t, "id") is not None) == ("toolu_snooze",)
    assert _tc(_tc(tool_calls[0], "function"), "name") == "snooze"
    assert json.loads("".join(_tc(_tc(t, "function"), "arguments") or "" for t in tool_calls)) == {}


def test_anthropic_stream_tool_call_keeps_the_programmatic_caller(wire):
    caller = {"type": "code_execution_20250825", "tool_id": "srvtoolu_snooze"}
    tool_calls = _stream_one_anthropic_tool_use(
        wire, {"type": "tool_use", "id": "toolu_snooze", "name": "snooze", "input": {}, "caller": caller}
    )
    assert _tc(tool_calls[0], "id") == "toolu_snooze"
    dumped = tool_calls[0] if isinstance(tool_calls[0], dict) else tool_calls[0].model_dump()
    assert dumped["caller"] == caller


def test_text_and_tool_streaming_has_index_zero():
    _all_index_zero(
        [
            _MESSAGE_START,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "I need to search..."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me help you"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tool_123", "name": "search", "input": {}}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"query"'}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ': "test"}'}},
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 10}},
        ]
    )


def test_multiple_tools_streaming_has_index_zero():
    _all_index_zero(
        [
            _MESSAGE_START,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tool_1", "name": "search", "input": {}}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tool_2", "name": "get", "input": {}}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        ]
    )


def test_streamed_tool_search_tool_result_is_kept_in_tool_results():
    search_result = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {"type": "tool_search_tool_search_result", "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}]},
    }
    parsed = _iterator().parse({"type": "content_block_start", "index": 1, "content_block": search_result})
    assert parsed.choices[0].delta.provider_specific_fields == {"tool_results": [search_result]}


def test_streaming_chunks_have_stable_ids():
    it = _iterator()
    one = it.parse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}})
    two = it.parse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}})
    assert one.id == two.id == it.id


def _tool_calls_emitted(events):
    it = _iterator()
    out = []
    for e in events:
        parsed = it.parse(e)
        if parsed.choices and parsed.choices[0].delta.tool_calls:
            out += parsed.choices[0].delta.tool_calls
    return out


def test_web_search_tool_result_no_extra_tool_calls():
    result_block = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01ABC123", "content": []}
    assert (
        _tool_calls_emitted(
            [
                {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "id": "srvtoolu_01ABC123", "name": "web_search"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"query": "test"}'}},
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1, "content_block": result_block},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
                {"type": "content_block_stop", "index": 1},
                {"type": "content_block_start", "index": 2, "content_block": result_block},
                {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
                {"type": "content_block_stop", "index": 2},
            ]
        )
        == []
    )


def _server_search_then_answer(*partial_json):
    return (
        {"type": "message_start", "message": {"id": "msg_01", "model": "claude-opus-5-5", "usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Web", "name": "web_search", "input": {}}},
        *({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": f}} for f in partial_json),
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01Web", "content": []}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Paris is in France."}},
        {"type": "content_block_stop", "index": 2},
    )


_SERVER_SEARCH_THEN_ANSWER = _server_search_then_answer('{"query": "Paris"}')
_CLIENT_TOOL_CALL = (
    {"type": "content_block_start", "index": 3, "content_block": {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {}}},
    {"type": "content_block_delta", "index": 3, "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'}},
    {"type": "content_block_stop", "index": 3},
)


def _message_delta(stop_reason):
    return {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 20}}


_PARIS_SEARCH = ("srvtoolu_01Web", "web_search", '{"query": "Paris"}')


def _assemble_stream(events):
    return stream_chunk_builder(chunks=_stream_through_feed("claude-sonnet-4-6", events), messages=[{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    ("events", "expected_tool_calls", "expected_finish_reason", "expected_server_tool_call"),
    [
        pytest.param((*_SERVER_SEARCH_THEN_ANSWER, _message_delta("end_turn")), [], "stop", _PARIS_SEARCH, id="server_tool_only"),
        pytest.param(
            (*_SERVER_SEARCH_THEN_ANSWER, *_CLIENT_TOOL_CALL, _message_delta("tool_use")),
            [("toolu_01Weather", "get_weather", '{"city": "Paris"}')],
            "tool_calls",
            _PARIS_SEARCH,
            id="server_tool_then_client_tool",
        ),
        pytest.param(
            (*_server_search_then_answer('{"que', 'ry": "Pa', 'ris"}'), _message_delta("end_turn")),
            [],
            "stop",
            _PARIS_SEARCH,
            id="server_tool_input_split_across_deltas",
        ),
        pytest.param(
            (*_server_search_then_answer(), _message_delta("end_turn")),
            [],
            "stop",
            ("srvtoolu_01Web", "web_search", "{}"),
            id="server_tool_with_empty_input",
        ),
    ],
)
def test_streamed_server_tool_use_is_not_returned_as_a_client_tool_call(
    events, expected_tool_calls, expected_finish_reason, expected_server_tool_call
):
    choice = _assemble_stream(events).choices[0]
    assert (choice.message.tool_calls is None) == (not expected_tool_calls)
    assert [(c.id, c.function.name, c.function.arguments) for c in choice.message.tool_calls or ()] == expected_tool_calls
    assert choice.finish_reason == expected_finish_reason
    assert choice.message.content == "Paris is in France."
    fields = choice.message.provider_specific_fields
    assert [(c["id"], c["function"].get("name"), c["function"].get("arguments")) for c in fields["server_tool_calls"]] == [
        expected_server_tool_call
    ]
    assert [r["tool_use_id"] for r in fields["web_search_results"]] == ["srvtoolu_01Web"]


def _last_web_search_results(events):
    it = _iterator()
    found = None
    for e in events:
        fields = it.parse(e).choices[0].delta.provider_specific_fields
        if fields and "web_search_results" in fields:
            found = fields["web_search_results"]
    return found


def test_web_search_tool_result_captured_in_provider_specific_fields():
    results = _last_web_search_results(
        [
            _MESSAGE_START,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "id": "srvtoolu_01ABC123", "name": "web_search"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"query": "otter facts"}'}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_01ABC123",
                    "content": [
                        {"type": "web_search_result", "url": "https://example.com/otters", "title": "Fun Otter Facts", "encrypted_content": "abc123encrypted"},
                        {"type": "web_search_result", "url": "https://example.com/otters2", "title": "More Otter Facts", "encrypted_content": "def456encrypted"},
                    ],
                },
            },
            {"type": "content_block_stop", "index": 1},
        ]
    )
    assert results is not None
    assert len(results) == 1
    assert results[0]["type"] == "web_search_tool_result"
    assert results[0]["tool_use_id"] == "srvtoolu_01ABC123"
    assert len(results[0]["content"]) == 2
    assert results[0]["content"][0]["title"] == "Fun Otter Facts"


_WEB_FETCH_RESULT = {
    "type": "web_fetch_tool_result",
    "tool_use_id": "srvtoolu_01ABC123",
    "content": {
        "type": "web_fetch_result",
        "url": "https://example.com",
        "retrieved_at": "2025-12-16T19:28:29.758000+00:00",
        "content": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Hello World"}, "title": "Example Page"},
    },
}


def test_web_fetch_tool_result_captured_in_provider_specific_fields():
    results = _last_web_search_results(
        [
            _MESSAGE_START,
            {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "id": "srvtoolu_01ABC123", "name": "web_fetch"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"url": "https://example.com"}'}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": _WEB_FETCH_RESULT},
            {"type": "content_block_stop", "index": 1},
        ]
    )
    assert results is not None
    assert len(results) == 1
    assert results[0]["type"] == "web_fetch_tool_result"
    assert results[0]["tool_use_id"] == "srvtoolu_01ABC123"
    assert results[0]["content"]["url"] == "https://example.com"
    assert results[0]["content"]["content"]["title"] == "Example Page"


def test_web_fetch_tool_result_no_extra_tool_calls():
    assert (
        _tool_calls_emitted(
            [
                {"type": "content_block_start", "index": 1, "content_block": _WEB_FETCH_RESULT},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
                {"type": "content_block_stop", "index": 1},
            ]
        )
        == []
    )


def test_anthropic_streaming_function_call_arguments_are_assembled(wire):
    _reply_stream(
        wire,
        _sse(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_tool_stream",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [],
                    "usage": {"input_tokens": 5, "output_tokens": 1},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_weather", "name": "get_current_weather", "input": {}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"location":"Bos'}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": 'ton","unit":"fahrenheit"}'}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 7}},
            {"type": "message_stop"},
        ),
    )
    messages = [{"role": "user", "content": "Check the weather in Boston"}]
    chunks = tuple(
        literllm.completion(
            model="anthropic/claude-haiku-4-5-20251001",
            messages=messages,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_weather",
                        "description": "Get the weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
                            "required": ["location", "unit"],
                        },
                    },
                }
            ],
            stream=True,
            api_key="test-anthropic-key",
            api_base=_base(wire),
        )
    )
    deltas = [t for c in chunks if c.choices for t in (c.choices[0].delta.tool_calls or ())]
    names = tuple(_tc(_tc(t, "function"), "name") for t in deltas if _tc(_tc(t, "function"), "name") is not None)
    assert names == ("get_current_weather",)
    assert json.loads("".join(_tc(_tc(t, "function"), "arguments") or "" for t in deltas)) == {"location": "Boston", "unit": "fahrenheit"}
    assembled = stream_chunk_builder(chunks=list(chunks), messages=messages)
    assert assembled.choices[0].message.tool_calls[0].function.name == "get_current_weather"
    assert json.loads(assembled.choices[0].message.tool_calls[0].function.arguments) == {"location": "Boston", "unit": "fahrenheit"}
    assert assembled.choices[0].finish_reason == "tool_calls"


def test_anthropic_streaming_invalid_key_maps_to_authentication_error(wire):
    wire.reply(status=401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid API key"}})
    with pytest.raises(literllm.AuthenticationError) as exc_info:
        literllm.completion(
            model="anthropic/claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "Say hello"}],
            stream=True,
            api_key="bad-anthropic-key",
            api_base=_base(wire),
        )
    assert exc_info.value.status_code == 401
    assert exc_info.value.llm_provider == "anthropic"
    assert wire.requests[-1].headers["x-api-key"] == "bad-anthropic-key"


def _message_stream_events(stop_reason, stop_details):
    return (
        {
            "type": "message_start",
            "message": {
                "id": ANTHROPIC_DOCS_REFUSAL_MESSAGE["id"],
                "type": "message",
                "role": "assistant",
                "model": ANTHROPIC_DOCS_REFUSAL_MESSAGE["model"],
                "content": [],
                "usage": {"input_tokens": 412, "output_tokens": 0},
            },
        },
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details}, "usage": {"output_tokens": 0}},
        {"type": "message_stop"},
    )


def test_streamed_refusal_stop_details_reach_the_assembled_message():
    stop_details = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    assembled = _assemble_stream(_message_stream_events("refusal", stop_details))
    assert assembled.choices[0].finish_reason == "content_filter"
    fields = assembled.choices[0].message.provider_specific_fields
    assert fields["stop_reason"] == "refusal"
    assert fields["stop_details"] == stop_details


def test_streamed_refusal_explanation_reaches_the_client_as_the_message_refusal():
    stop_details = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    assembled = _assemble_stream(_message_stream_events("refusal", stop_details))
    assert assembled.choices[0].message.refusal == stop_details["explanation"]


def test_streamed_refusal_without_an_explanation_sets_no_message_refusal():
    assembled = _assemble_stream(_message_stream_events("refusal", {"type": "refusal", "category": "cyber", "explanation": None}))
    assert assembled.choices[0].message.get("refusal") is None


def test_streamed_end_turn_carries_no_stop_details():
    assembled = _assemble_stream(_message_stream_events("end_turn", None))
    assert assembled.choices[0].finish_reason == "stop"
    fields = assembled.choices[0].message.provider_specific_fields or {}
    assert "stop_details" not in fields
    assert "stop_reason" not in fields


def test_message_start_surfaces_input_transformations_on_the_first_chunk():
    input_transformations = [{"type": "thinking_block_binding", "count": 2}]
    chunk = {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 1},
            "input_transformations": input_transformations,
        },
    }
    first_chunk = _iterator().parse(chunk)
    assert first_chunk.choices[0].delta.provider_specific_fields == {"input_transformations": input_transformations}
    assert first_chunk.model == "claude-sonnet-4-6"


def test_message_start_without_input_transformations_has_no_provider_specific_fields():
    chunk = {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6", "content": []}}
    assert _iterator().parse(chunk).choices[0].delta.provider_specific_fields is None


def _served_model_stream_chunks(model):
    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_served",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
                **({"model": model} if model is not None else {}),
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]


def test_message_start_model_is_carried_on_stream_chunks():
    it = _iterator()
    assert all(it.parse(c).model == "claude-served-1" for c in _served_model_stream_chunks("claude-served-1"))


def test_message_start_without_model_leaves_chunk_model_unset():
    it = _iterator()
    assert all(it.parse(c).model is None for c in _served_model_stream_chunks(None))


def test_anthropic_chat_completion_picks_the_beta_row_by_api_base(wire):
    # Only the Anthropic API row: Azure Foundry bases are out of scope (D1).
    wire.reply(json=_anthropic_message("ok", model="claude-sonnet-4-6"))
    literllm.completion(
        model="anthropic/claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Say ok"}],
        api_base=_base(wire),
        api_key="test-key",
        extra_headers={"anthropic-beta": "advisor-tool-2026-03-01,thinking-binding-controls-2026-08-01"},
    )
    sent = wire.requests[-1].headers["anthropic-beta"]
    assert frozenset(sent.split(",")) == frozenset({"advisor-tool-2026-03-01", "thinking-binding-controls-2026-08-01"})


_BASH_TOOL = {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}
_KIMI_TOOL_ROUND = [
    {"role": "user", "content": "run ls"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "functions.Bash:0", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls"}'}}],
    },
    {"role": "tool", "tool_call_id": "functions.Bash:0", "content": "README.md"},
]
_KIMI_FUNCTION_RESULT_ROUND = [*_KIMI_TOOL_ROUND[:2], {"role": "function", "name": "Bash", "tool_call_id": "functions.Bash:0", "content": "README.md"}]


@pytest.mark.parametrize("messages", [_KIMI_TOOL_ROUND, _KIMI_FUNCTION_RESULT_ROUND], ids=["tool-result", "function-result"])
@pytest.mark.parametrize(("sent_id",), [pytest.param("functions_Bash_0", id="anthropics-own-api")])
def test_anthropic_chat_renames_tool_call_ids_only_for_an_upstream_that_enforces_anthropics_pattern(wire, sent_id, messages):
    # The vLLM-base row (an upstream that keeps ids) is another backend, out of scope (D1).
    wire.reply(json=_anthropic_message("done", model="kimi-k2"))
    literllm.completion(model="anthropic/kimi-k2", messages=messages, tools=[_BASH_TOOL], api_base=_base(wire), api_key="sk-test")
    assistant, results = wire.requests[-1].json()["messages"][1:3]
    sent = (
        next(b["id"] for b in assistant["content"] if b["type"] == "tool_use"),
        next(b["tool_use_id"] for b in results["content"] if b["type"] == "tool_result"),
    )
    assert sent == (sent_id, sent_id)


# --- json mode: the response_format tool's answer, envelopes unwrapped ---

import sys  # noqa: E402
from itertools import chain  # noqa: E402
from typing import Final  # noqa: E402

from literllm import ModelResponseStream  # noqa: E402

response_format_schema = envelope.schema_of


def _rf_iterator(schema):
    stream = ChatStream("claude-sonnet-4-6", messages=[], params={})
    stream.json_mode = True
    stream.response_format_schema = schema
    return stream


_STREAMED_RISK_SCHEMA: Final = {
    "type": "object",
    "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["tier", "summary"],
}
_STREAMED_RISK_OBJECT: Final = {"tier": 3, "summary": "Two-hour read-only window on the loyalty APIs"}
_STREAMED_CONTACT_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
    "additionalProperties": False,
}
_STREAMED_BOOK_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "author": {"type": "string"}},
            "required": ["title", "author"],
        },
    },
    "required": ["name", "parameters"],
    "additionalProperties": False,
}
_STREAMED_CONTACT: Final = {"name": "Ada", "email": "ada@example.com"}
_STREAMED_PERSON_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}
_STREAMED_PERSON: Final = {"name": "Ada", "age": 36}


def _json_tool_events(fragments: tuple[str, ...]) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-emulated-structured-output",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {}},
        },
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}}
            for fragment in fragments
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
    )


def _streamed_json_mode_contents(
    fragments: tuple[str, ...], schema: dict[str, object] = _STREAMED_RISK_SCHEMA
) -> tuple[str, ...]:
    iterator = _rf_iterator(response_format_schema(schema))

    chunks = tuple(iterator.parse(event) for event in _json_tool_events(fragments))
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    return tuple(chunk.choices[0].delta.content or "" for chunk in chunks)


def _schemaless_streamed_json_mode_contents(fragments: tuple[str, ...]) -> str:
    iterator: Final = _rf_iterator(None)
    chunks: Final = tuple(iterator.parse(event) for event in _json_tool_events(fragments))
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)


@pytest.mark.parametrize(
    "fragments",
    [
        ('{"summary":"', "48420083852775e76508", '"}'),
        ('{"summary":"', "1e5", '"}'),
        ('{"outer":', '{"values": [3, 5]}', "}"),
    ],
)
def test_streamed_json_mode_without_schema_preserves_argument_fragments(fragments: tuple[str, ...]) -> None:
    assert _schemaless_streamed_json_mode_contents(fragments) == "".join(fragments)


_DIGITS_PAST_THE_INT_LIMIT: Final = "1" * (sys.get_int_max_str_digits() + 1)


@pytest.mark.parametrize(
    ("fragments", "expected"),
    [
        (('{"values": [3, 5]}',), "[3, 5]"),
        ((" ", '{"values": [3, 5]}', " "), " [3, 5] "),
        (('{"count": 1e400}',), '{"count": 1e400}'),
        (('{"values": [1e400]}',), "[1e400]"),
        pytest.param(
            ('{"values": [' + _DIGITS_PAST_THE_INT_LIMIT + "]}",),
            "[" + _DIGITS_PAST_THE_INT_LIMIT + "]",
            id="values-int-over-digit-limit",
        ),
        pytest.param(
            ('{"n": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",),
            '{"n": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="int-over-digit-limit",
        ),
        (('{"n": 1e5}',), '{"n": 1e5}'),
        (('{"values": false}',), "false"),
        (('{"values": null}',), '{"values": null}'),
        (("[1, 2]",), "[1, 2]"),
        (('"x"',), '"x"'),
        (("5",), "5"),
        pytest.param(
            ('{"values": ' + "[" * 300 + "]" * 300 + "}",),
            "[" * 300 + "]" * 300,
            id="values-nested-300-levels",
        ),
        pytest.param(
            ('{"values": ' + "[" * 100000 + "]" * 100000 + "}",),
            '{"values": ' + "[" * 100000 + "]" * 100000 + "}",
            id="nesting-over-recursion-limit",
        ),
    ],
)
def test_streamed_json_mode_without_schema_unwraps_values_only_from_a_one_piece_input(
    fragments: tuple[str, ...], expected: str
) -> None:
    assert _schemaless_streamed_json_mode_contents(fragments) == expected


def test_streamed_json_mode_without_schema_unwraps_each_json_tool_blocks_one_piece_input() -> None:
    json_tool_block: Final = {"type": "tool_use", "id": "toolu_1", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {}}
    events: Final = _message_events(
        (json_tool_block, ({"type": "input_json_delta", "partial_json": '{"values": [1]}'},)),
        ({**json_tool_block, "id": "toolu_2"}, ({"type": "input_json_delta", "partial_json": '{"values": [2]}'},)),
    )
    iterator: Final = _rf_iterator(None)
    chunks: Final = tuple(iterator.parse(event) for event in events)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "[1][2]"


def test_streamed_json_mode_envelope_is_unwrapped_when_the_block_ends():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_RISK_OBJECT})
    fragments = (envelope[:9], envelope[9:40], envelope[40:])

    contents = _streamed_json_mode_contents(fragments)

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_schema_object_streams_as_it_arrives():
    answer = json.dumps(_STREAMED_RISK_OBJECT)
    fragments = (answer[:4], answer[4:12], answer[12:])

    contents = _streamed_json_mode_contents(fragments)

    assert "".join(contents) == answer
    assert contents[3:] == (answer[:12], answer[12:-1], "", "}")


def test_streamed_json_mode_truncated_output_is_passed_through_untouched():
    contents = _streamed_json_mode_contents(('{"na', 'me": "json_tool_call", "parameters": {"tier": 3'))

    assert "".join(contents) == '{"name": "json_tool_call", "parameters": {"tier": 3'


def _block_events(
    index: int, block: dict[str, object], deltas: tuple[dict[str, object], ...]
) -> tuple[dict[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": block},
        *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
        {"type": "content_block_stop", "index": index},
    )


def _message_events(*blocks: tuple[dict[str, object], tuple[dict[str, object], ...]]) -> tuple[dict[str, object], ...]:
    starts_and_deltas: Final = tuple(
        chain.from_iterable(_block_events(index, block, deltas) for index, (block, deltas) in enumerate(blocks))
    )
    return (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        *starts_and_deltas,
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 40},
        },
    )


_THINKING_BLOCK: Final = (
    {"type": "thinking", "thinking": "", "signature": ""},
    ({"type": "thinking_delta", "thinking": "7 * 142 = 994"}, {"type": "signature_delta", "signature": "sig"}),
)
_PREAMBLE_BLOCK: Final = (
    {"type": "text", "text": ""},
    ({"type": "text_delta", "text": "**Working it out:** "}, {"type": "text_delta", "text": "the count is **120**"}),
)


def _json_tool_block(answer: dict[str, object]) -> tuple[dict[str, object], tuple[dict[str, object], ...]]:
    encoded: Final = json.dumps(answer)
    return (
        {"type": "tool_use", "id": "toolu_1", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {}},
        tuple({"type": "input_json_delta", "partial_json": part} for part in (encoded[:5], encoded[5:])),
    )


def _parse_stream(
    events: tuple[dict[str, object], ...], schema: dict[str, object] | None = _STREAMED_PERSON_SCHEMA
) -> tuple[ModelResponseStream, ...]:
    iterator: Final = _rf_iterator(None if schema is None else response_format_schema(schema))

    return tuple(iterator.parse(event) for event in events)


def _joined_content(chunks: tuple[ModelResponseStream, ...]) -> str:
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)


def test_streamed_json_mode_drops_prose_written_before_the_json_tool():
    chunks: Final = _parse_stream(_message_events(_THINKING_BLOCK, _PREAMBLE_BLOCK, _json_tool_block(_STREAMED_PERSON)))

    assert json.loads(_joined_content(chunks)) == _STREAMED_PERSON
    assert "".join(getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in chunks) == (
        "7 * 142 = 994"
    )
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)


def test_streamed_json_mode_returns_prose_when_claude_skips_the_json_tool():
    chunks: Final = _parse_stream(_message_events(_THINKING_BLOCK, _PREAMBLE_BLOCK))

    assert _joined_content(chunks) == "**Working it out:** the count is **120**"


def test_streamed_json_mode_sends_prose_ahead_of_a_caller_tool_call():
    caller_tool: Final = (
        {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {}},
        ({"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},),
    )

    chunks: Final = _parse_stream(_message_events(_PREAMBLE_BLOCK, caller_tool))
    tool_chunk_index: Final = next(i for i, chunk in enumerate(chunks) if chunk.choices[0].delta.tool_calls)

    assert _joined_content(chunks[: tool_chunk_index + 1]) == "**Working it out:** the count is **120**"
    assert chunks[tool_chunk_index].choices[0].delta.tool_calls[0].function.name == "get_weather"


def test_streamed_native_output_text_is_not_held_back():
    answer: Final = json.dumps(_STREAMED_PERSON)
    text_block: Final = (
        {"type": "text", "text": ""},
        tuple({"type": "text_delta", "text": part} for part in (answer[:6], answer[6:])),
    )

    chunks: Final = _parse_stream(_message_events(text_block), schema=None)

    assert tuple(chunk.choices[0].delta.content for chunk in chunks[2:4]) == (answer[:6], answer[6:])


def test_streamed_json_mode_tool_name_envelope_is_unwrapped_when_name_is_a_schema_property():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_CONTACT})

    contents = _streamed_json_mode_contents((envelope[:6], envelope[6:24], envelope[24:]), _STREAMED_CONTACT_SCHEMA)

    assert json.loads("".join(contents)) == _STREAMED_CONTACT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_name_property_answer_streams_once_its_name_value_is_known():
    answer = json.dumps(_STREAMED_CONTACT)

    contents = _streamed_json_mode_contents((answer[:6], answer[6:24], answer[24:]), _STREAMED_CONTACT_SCHEMA)

    assert "".join(contents) == answer
    assert contents[2:] == ("", answer[:24], answer[24:-1], "", "}")


def test_streamed_json_mode_partial_name_value_waits_for_the_value_to_close():
    answer = json.dumps({"name": "Ada"})

    contents = _streamed_json_mode_contents((answer[:11], answer[11:]), _STREAMED_CONTACT_SCHEMA)

    assert "".join(contents) == answer
    assert contents[2:] == ("", answer[:-1], "", "}")


@pytest.mark.parametrize(
    "schema, answer",
    [
        pytest.param(
            {"type": "object", "additionalProperties": {"type": "integer"}},
            {"alpha": 1, "beta": 2, "gamma": 3},
            id="schema_without_properties",
        ),
        pytest.param(
            _STREAMED_RISK_SCHEMA,
            {"rev": 2, **_STREAMED_RISK_OBJECT},
            id="undeclared_first_key_holding_a_number",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "additionalProperties": {"type": "object"},
            },
            {"user_1": {"summary": "likes tea", "visits": 3}},
            id="undeclared_key_the_schema_allows",
        ),
    ],
)
def test_streamed_json_mode_answer_that_cannot_be_an_envelope_streams_as_it_arrives(
    schema: dict[str, object], answer: dict[str, object]
):
    encoded = json.dumps(answer)

    contents = _streamed_json_mode_contents((encoded[:12], encoded[12:24], encoded[24:]), schema)

    assert "".join(contents) == encoded
    assert contents[2:] == (encoded[:12], encoded[12:24], encoded[24:-1], "}", "")


def test_streamed_json_mode_text_label_then_an_object_streams_once_the_object_opens():
    encoded = json.dumps({"note": "read-only window", "meta": {"score": 7}})
    object_opens = encoded.index('{"score"') + 1

    contents = _streamed_json_mode_contents(
        (encoded[:12], encoded[12:object_opens], encoded[object_opens:]),
        {"type": "object", "properties": {"score": {"type": "integer"}}},
    )

    assert contents[2:] == ("", encoded[:object_opens], encoded[object_opens:-1], "}", "")


@pytest.mark.parametrize(
    "schema, values",
    [
        pytest.param(
            {"type": "object", "additionalProperties": True}, {"alpha": 1, "beta": 2}, id="schema_without_properties"
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "additionalProperties": {"type": "object"},
            },
            {"user_1": {"summary": "likes tea"}},
            id="undeclared_key_the_schema_allows",
        ),
        pytest.param(_STREAMED_RISK_SCHEMA, [3, 5, 8], id="values_holding_a_list"),
    ],
)
def test_streamed_json_mode_values_wrapper_is_unwrapped_like_the_non_stream_answer(
    schema: dict[str, object], values: object
):
    wrapped = {"values": values}
    encoded = json.dumps(wrapped)

    contents = _streamed_json_mode_contents((encoded[:6], encoded[6:14], encoded[14:]), schema)

    assert json.loads("".join(contents)) == values
    assert json.loads("".join(contents)) == envelope.unwrap_envelope(
        wrapped, response_format_schema(schema), RESPONSE_FORMAT_TOOL_NAME
    )


def test_streamed_json_mode_declared_values_key_streams_as_it_arrives():
    schema = {"type": "object", "properties": {"values": {"type": "array"}}, "required": ["values"]}
    answer = json.dumps({"values": [3, 5, 8]})

    contents = _streamed_json_mode_contents((answer[:6], answer[6:14], answer[14:]), schema)

    assert "".join(contents) == answer
    assert contents[3:] == (answer[:14], answer[14:-1], "", "}")


def test_streamed_json_mode_string_label_answer_streams_once_the_next_key_is_declared():
    answer = json.dumps({"note": "read-only window", **_STREAMED_RISK_OBJECT})

    contents = _streamed_json_mode_contents((answer[:12], answer[12:40], answer[40:]))

    assert "".join(contents) == answer
    assert contents[2:] == ("", answer[:40], answer[40:-1], "}", "")


@pytest.mark.parametrize(
    "envelope",
    [
        pytest.param(
            {"parameter_name": "RiskAssessment", "parameter_value": _STREAMED_RISK_OBJECT}, id="schema_name_label"
        ),
        pytest.param(
            {"$FUNCTION_NAME": RESPONSE_FORMAT_TOOL_NAME, "PARAMETER_VALUE": _STREAMED_RISK_OBJECT},
            id="foreign_tool_name_key",
        ),
    ],
)
def test_streamed_json_mode_string_label_envelope_is_unwrapped_when_the_block_ends(envelope: dict[str, object]):
    encoded = json.dumps(envelope)

    contents = _streamed_json_mode_contents((encoded[:12], encoded[12:40], encoded[40:]))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_two_level_envelope_is_unwrapped_when_the_block_ends():
    envelope = json.dumps({"parameter": {"value": _STREAMED_RISK_OBJECT}})

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:30], envelope[30:]))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_accepted_answer_naming_the_tool_is_kept_whole():
    answer = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"title": "Dune", "author": "Frank Herbert"}})

    contents = _streamed_json_mode_contents((answer[:9], answer[9:40], answer[40:]), _STREAMED_BOOK_SCHEMA)

    assert json.loads("".join(contents)) == json.loads(answer)
    assert contents[:-2] == ("",) * (len(contents) - 2)


@pytest.mark.parametrize(
    "answer, schema",
    [
        pytest.param(
            '{"name":"json_tool_call","parameters":{"title":"Dune","author":"Frank Herbert"}}',
            _STREAMED_BOOK_SCHEMA,
            id="answer_naming_the_tool",
        ),
        pytest.param('{"city":"café 東京","country":"France"}', _STREAMED_RISK_SCHEMA, id="string_labels_only"),
    ],
)
def test_streamed_json_mode_held_answer_without_an_envelope_keeps_the_model_text(
    answer: str, schema: dict[str, object]
):
    contents = _streamed_json_mode_contents((answer[:9], answer[9:30], answer[30:]), schema)

    assert "".join(contents) == answer
    assert contents[:-2] == ("",) * (len(contents) - 2)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(
            '{"name":"json_tool_call","parameters":{"tier":1e400,"summary":"x"}}',
            '{"tier": 1e400, "summary": "x"}',
            id="number_past_a_float",
        ),
        pytest.param(
            '{"name":"json_tool_call","parameters":{"tier":-' + _DIGITS_PAST_THE_INT_LIMIT + ',"summary":"x"}}',
            '{"tier": -' + _DIGITS_PAST_THE_INT_LIMIT + ', "summary": "x"}',
            id="negative_integer_past_the_digit_limit",
        ),
        pytest.param('{"values":[1e400, 2.5]}', "[1e400, 2.5]", id="values_number_past_a_float"),
        pytest.param(
            '{"name":"json_tool_call","parameters":{"tier":1e-400,"summary":"x"}}',
            '{"tier": 1e-400, "summary": "x"}',
            id="number_below_a_float",
        ),
        pytest.param(
            '{"values":[1e400, 1e-400, 0.0e5]}', "[1e400, 1e-400, 0.0]", id="values_numbers_past_a_float_both_ways"
        ),
    ],
)
def test_streamed_json_mode_held_answer_keeps_out_of_range_numbers_as_the_model_wrote_them(answer: str, expected: str):
    contents = _streamed_json_mode_contents((answer[:9], answer[9:30], answer[30:]))

    assert "".join(contents) == expected


def test_envelope_verdict_holds_a_prefix_that_stays_undecided_past_the_limit():
    schema = response_format_schema(_STREAMED_RISK_SCHEMA)
    assert schema is not None
    never_closing_key = '{"' + "k" * 5000

    assert envelope.envelope_verdict(never_closing_key[:100], schema, RESPONSE_FORMAT_TOOL_NAME) == "undecided"
    assert envelope.envelope_verdict(never_closing_key, schema, RESPONSE_FORMAT_TOOL_NAME) == "hold"


def test_streamed_json_mode_answer_with_a_foreign_name_matches_the_non_streamed_answer():
    answer = {"name": "Person", "parameters": _STREAMED_PERSON}
    encoded = json.dumps(answer)
    schema = response_format_schema(_STREAMED_PERSON_SCHEMA)
    assert schema is not None

    contents = _streamed_json_mode_contents((encoded[:16], encoded[16:34], encoded[34:]), _STREAMED_PERSON_SCHEMA)

    assert "".join(contents) == encoded
    assert envelope.unwrap_envelope(answer, schema, RESPONSE_FORMAT_TOOL_NAME) == answer


def test_streamed_json_mode_tool_name_envelope_around_an_input_wrapper_is_unwrapped_to_the_answer():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": {"input": _STREAMED_RISK_OBJECT}})

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:40], envelope[40:]))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_unwrapped_answer_keeps_non_ascii_text():
    answer = {"tier": 3, "summary": "Hôtel Lutetia, 東京"}
    envelope = json.dumps({"input": answer}, ensure_ascii=False)

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:30], envelope[30:]))

    assert "Hôtel Lutetia, 東京" in "".join(contents)
    assert json.loads("".join(contents)) == answer


def test_streamed_json_mode_unwrapped_answer_with_a_lone_surrogate_stays_utf8_encodable():
    answer = {"tier": 3, "summary": "smile \ud83d end"}
    envelope = json.dumps({"input": answer})

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:30], envelope[30:]))

    assert json.loads("".join(contents).encode("utf-8")) == answer


_CUT_STREAM_FRAGMENTS: Final = (
    pytest.param(
        json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_RISK_OBJECT})[:-1],
        id="held_envelope",
    ),
    pytest.param(json.dumps(_STREAMED_RISK_OBJECT), id="streamed_answer"),
)


def _cut_stream_lines(sent: str) -> tuple[bytes, ...]:
    events: Final = _json_tool_events((sent[:9], sent[9:30], sent[30:]))
    return tuple(f"data: {json.dumps(event)}\n".encode() for event in events[:-2])


def _cut_stream_iterator(sync_stream, streaming_response):
    stream = _rf_iterator(response_format_schema(_STREAMED_RISK_SCHEMA))
    if sync_stream:

        def run():
            for line in streaming_response:
                yield from stream.feed(line.decode())
            yield from stream.finish()

        return run()

    async def arun():
        async for line in streaming_response:
            for chunk in stream.feed(line.decode()):
                yield chunk
        for chunk in stream.finish():
            yield chunk

    return arun()


@pytest.mark.parametrize("sent", _CUT_STREAM_FRAGMENTS)
def test_streamed_json_mode_text_is_delivered_when_the_stream_ends_before_the_block_stops(sent: str):
    iterator = _cut_stream_iterator(True, iter(_cut_stream_lines(sent)))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in iterator) == sent


@pytest.mark.parametrize("sent", _CUT_STREAM_FRAGMENTS)
def test_async_streamed_json_mode_text_is_delivered_when_the_stream_ends_before_the_block_stops(sent: str):
    async def lines():
        for line in _cut_stream_lines(sent):
            yield line

    async def collect():
        iterator = _cut_stream_iterator(False, lines())
        return "".join([chunk.choices[0].delta.content or "" async for chunk in iterator])

    assert asyncio.run(collect()) == sent


def test_streamed_json_mode_complete_envelope_is_unwrapped_when_the_stream_ends_before_the_block_stops():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_RISK_OBJECT})

    iterator = _cut_stream_iterator(True, iter(_cut_stream_lines(envelope)))

    assert json.loads("".join(chunk.choices[0].delta.content or "" for chunk in iterator)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_answer_keyed_by_a_required_only_name_is_kept_whole():
    required_only_schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["payload"]}
    encoded = json.dumps({"payload": {"id": "abc", "rows": 3}})

    contents = _streamed_json_mode_contents((encoded[:12], encoded[12:24], encoded[24:]), required_only_schema)

    assert "".join(contents) == encoded


def _json_tool_block_events(index: int, encoded: str) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": f"toolu_{index}",
                "name": RESPONSE_FORMAT_TOOL_NAME,
                "input": {},
            },
        },
        *(
            {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": part}}
            for part in (encoded[:7], encoded[7:])
        ),
        {"type": "content_block_stop", "index": index},
    )


def _streamed_json_tool_blocks(
    blocks: tuple[str, ...], schema: dict[str, object] = _STREAMED_RISK_SCHEMA
) -> tuple[str, ...]:
    message_start, *_, message_delta = _json_tool_events(())
    events = (
        message_start,
        *chain.from_iterable(_json_tool_block_events(index, encoded) for index, encoded in enumerate(blocks)),
        message_delta,
    )
    iterator = _rf_iterator(response_format_schema(schema))

    chunks = tuple(iterator.parse(event) for event in events)
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    return tuple(chunk.choices[0].delta.content or "" for chunk in chunks)


_STREAMED_TIER_FIELD: Final = json.dumps(
    {"$FUNCTION_NAME": "RiskAssessment", "$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": _STREAMED_RISK_OBJECT["tier"]}
)
_STREAMED_SUMMARY_FIELD: Final = json.dumps(
    {
        "$FUNCTION_NAME": "RiskAssessment",
        "$PARAMETER_NAME": "summary",
        "$PARAMETER_VALUE": _STREAMED_RISK_OBJECT["summary"],
    }
)


def test_streamed_json_mode_answer_split_into_one_block_per_field_arrives_as_one_object():
    contents = _streamed_json_tool_blocks((_STREAMED_TIER_FIELD, _STREAMED_SUMMARY_FIELD))

    assert json.loads(contents[-1]) == _STREAMED_RISK_OBJECT
    assert contents[:-1] == ("",) * (len(contents) - 1)


def test_streamed_json_mode_field_block_alone_keeps_the_model_text():
    contents = _streamed_json_tool_blocks((_STREAMED_TIER_FIELD,))

    assert "".join(contents) == _STREAMED_TIER_FIELD


def test_streamed_json_mode_whole_answer_after_a_field_block_keeps_the_order_the_model_sent():
    whole_answer = json.dumps(_STREAMED_RISK_OBJECT)

    contents = _streamed_json_tool_blocks((_STREAMED_TIER_FIELD, whole_answer))

    assert "".join(contents) == _STREAMED_TIER_FIELD + whole_answer


@pytest.mark.parametrize(
    "schema, answer",
    [
        pytest.param(_STREAMED_RISK_SCHEMA, _STREAMED_RISK_OBJECT, id="schema_with_a_required_list"),
        pytest.param(
            _STREAMED_CONTACT_SCHEMA, {"name": "unknown", "email": "unknown"}, id="every_field_holds_the_same_string"
        ),
    ],
)
def test_streamed_json_mode_answer_split_into_one_partial_object_per_field_arrives_as_one_object(
    schema: dict[str, object], answer: dict[str, object]
):
    blocks = tuple(json.dumps({name: value}) for name, value in answer.items())

    contents = _streamed_json_tool_blocks(blocks, schema)

    assert json.loads("".join(contents)) == answer
    assert contents[3] == blocks[0][:-1]


@pytest.mark.parametrize(
    ("blocks", "expected"),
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
def test_streamed_json_mode_split_fields_keep_out_of_range_numbers_as_the_model_wrote_them(
    blocks: tuple[str, ...], expected: str
):
    assert "".join(_streamed_json_tool_blocks(blocks)) == expected


@pytest.mark.parametrize(
    "blocks",
    [
        pytest.param((_STREAMED_TIER_FIELD, _STREAMED_SUMMARY_FIELD), id="one_block_per_field"),
        pytest.param(
            tuple(json.dumps({name: value}) for name, value in _STREAMED_RISK_OBJECT.items()),
            id="one_partial_object_per_field",
        ),
    ],
)
def test_streamed_json_mode_split_answer_arrives_as_one_object_when_the_stream_ends_in_its_last_block(
    blocks: tuple[str, ...],
):
    message_start, *_ = _json_tool_events(())
    events = (
        message_start,
        *chain.from_iterable(_json_tool_block_events(index, encoded) for index, encoded in enumerate(blocks)),
    )[:-1]

    iterator = _cut_stream_iterator(True, iter(tuple(f"data: {json.dumps(event)}\n".encode() for event in events)))

    assert json.loads("".join(chunk.choices[0].delta.content or "" for chunk in iterator)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_empty_object_then_field_blocks_arrives_as_one_object():
    blocks = ("{}", *(json.dumps({name: value}) for name, value in _STREAMED_RISK_OBJECT.items()))

    contents = _streamed_json_tool_blocks(blocks)

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_partial_objects_that_repeat_a_field_keep_the_order_the_model_sent():
    blocks = (json.dumps({"tier": 3}), json.dumps({"tier": 4}))

    contents = _streamed_json_tool_blocks(blocks)

    assert "".join(contents) == "".join(blocks)


def test_streamed_json_mode_text_after_the_answer_is_dropped_like_the_non_streamed_reply():
    answer = json.dumps(_STREAMED_RISK_OBJECT)
    message_start, *_, message_delta = _json_tool_events(())
    text_block = (
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": " Done."}},
        {"type": "content_block_stop", "index": 1},
    )

    chunks = _json_mode_stream_chunks((message_start, *_json_tool_block_events(0, answer), *text_block, message_delta))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == answer


def test_streamed_json_mode_envelope_whose_label_is_a_property_name_is_still_unwrapped():
    envelope = json.dumps({"$FUNCTION_NAME": "summary", "PARAMETER_VALUE": _STREAMED_RISK_OBJECT})

    contents = _streamed_json_tool_blocks((envelope,))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT


_STREAMED_OPTIONAL_RISK_SCHEMA: Final = {
    "type": "object",
    "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
}


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(_STREAMED_OPTIONAL_RISK_SCHEMA, id="no_required_keys"),
        pytest.param(
            {**_STREAMED_OPTIONAL_RISK_SCHEMA, "additionalProperties": True}, id="no_required_keys_and_open_to_others"
        ),
    ],
)
@pytest.mark.parametrize(
    "leading_label",
    [
        pytest.param({}, id="field_name_label_first"),
        pytest.param({"$FUNCTION_NAME": RESPONSE_FORMAT_TOOL_NAME}, id="tool_name_label_first"),
        pytest.param({"$FUNCTION_NAME": "RiskAssessment"}, id="schema_name_label_first"),
        pytest.param({"$FUNCTION_NAME": "RiskAssessment", "$CALL": "first"}, id="two_text_labels_first"),
    ],
)
def test_streamed_json_mode_split_answer_arrives_as_one_object_when_the_schema_requires_no_key(
    schema: dict[str, object], leading_label: dict[str, str]
):
    blocks = tuple(
        json.dumps({**leading_label, "$PARAMETER_NAME": name, "$PARAMETER_VALUE": value})
        for name, value in _STREAMED_RISK_OBJECT.items()
    )

    contents = _streamed_json_tool_blocks(blocks, schema)

    assert json.loads(contents[-1]) == _STREAMED_RISK_OBJECT
    assert contents[:-1] == ("",) * (len(contents) - 1)


def _json_mode_stream_chunks(events: tuple[dict[str, object], ...]) -> tuple[ModelResponseStream, ...]:
    iterator = _rf_iterator(response_format_schema(_STREAMED_RISK_SCHEMA))

    return tuple(iterator.parse(event) for event in events)


def test_streamed_json_mode_answer_beside_a_client_tool_call_keeps_that_call_usable():
    answer = json.dumps(_STREAMED_RISK_OBJECT)
    message_start, *_, message_delta = _json_tool_events(())
    weather_call = (
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_weather", "name": "get_weather", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
        },
        {"type": "content_block_stop", "index": 1},
    )

    chunks = _json_mode_stream_chunks(
        (message_start, *_json_tool_block_events(0, answer), *weather_call, message_delta)
    )

    tool_calls = tuple(chain.from_iterable(chunk.choices[0].delta.tool_calls or () for chunk in chunks))
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == answer
    assert {call.index for call in tool_calls} == {0}
    assert tool_calls[0].function.name == "get_weather"
    assert "".join(call.function.arguments or "" for call in tool_calls) == '{"city": "Paris"}'
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


def test_streamed_json_mode_answer_cut_at_max_tokens_ends_with_length():
    cut_answer = '{"tier": 3, "summ'
    *events, message_delta = _json_tool_events((cut_answer,))
    cut_message_delta = {**message_delta, "delta": {"stop_reason": "max_tokens", "stop_sequence": None}}

    chunks = _json_mode_stream_chunks((*events, cut_message_delta))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == cut_answer
    assert chunks[-1].choices[0].finish_reason == "length"



# --- line separators, and the provider's reply on an error ---

_LINE_SEPARATED_TEXT = "before\u2028between\u2029after"


@pytest.mark.parametrize("sync_stream", [True, False])
def test_streamed_text_keeps_unicode_line_separators(wire, sync_stream):
    _reply_stream(
        wire,
        _sse(
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": _LINE_SEPARATED_TEXT}},
        ),
    )
    chunks = _collect(
        sync_stream,
        model="anthropic/claude-haiku-5-5",
        messages=[{"role": "user", "content": "Hi"}],
        api_key="test-key",
        api_base=_base(wire),
        stream=True,
    )
    assert _streamed_text(chunks) == _LINE_SEPARATED_TEXT


_ANTHROPIC_WIRE_REJECTION = (
    b'{"type":"error","error":{"type":"invalid_request_error","message":"wire says no"},"request_id":"req_wire"}'
)
_ANTHROPIC_WIRE_SECRET = "sk-ant-wire-secret-value"


def _assert_exposes_anthropic_rejection(error):
    assert error.response.status_code == 400
    assert error.response.text == _ANTHROPIC_WIRE_REJECTION.decode()
    assert error.response.json() == json.loads(_ANTHROPIC_WIRE_REJECTION)
    assert "x-api-key" not in error.response.request.headers
    assert _ANTHROPIC_WIRE_SECRET not in repr(error.response.request.headers.raw)


def _rejecting_call(wire, sync, stream):
    wire.reply(status=400, headers={"content-type": "application/json"}, body=_ANTHROPIC_WIRE_REJECTION)
    kwargs = dict(
        model="anthropic/claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        api_key=_ANTHROPIC_WIRE_SECRET,
        api_base=_base(wire),
        stream=stream,
    )
    with pytest.raises(literllm.BadRequestError) as caught:
        if sync:
            r = literllm.completion(**kwargs)
            if stream:
                list(r)
        else:

            async def run():
                r = await literllm.acompletion(**kwargs)
                if stream:
                    [c async for c in r]

            asyncio.run(run())
    return caught.value


@pytest.mark.parametrize("stream", [False, True])
def test_completion_error_exposes_the_anthropic_reply(wire, stream):
    _assert_exposes_anthropic_rejection(_rejecting_call(wire, True, stream))


@pytest.mark.parametrize("stream", [False, True])
def test_acompletion_error_exposes_the_anthropic_reply(wire, stream):
    _assert_exposes_anthropic_rejection(_rejecting_call(wire, False, stream))


def test_make_sync_call_exposes_a_rejection_the_client_returned_without_raising(wire):
    error = _rejecting_call(wire, True, True)
    assert error.response.json() == json.loads(_ANTHROPIC_WIRE_REJECTION)


def test_served_model_reaches_assembled_stream_through_custom_stream_wrapper():
    served_model = "claude-served-1"
    chunks = _stream_through_feed("claude-requested", _served_model_stream_chunks(served_model))
    assert len(chunks) > 1
    for chunk in chunks[1:]:
        assert chunk._hidden_params["provider_response_model"] == served_model
    assembled = stream_chunk_builder(chunks=list(chunks), messages=[{"role": "user", "content": "hi"}])
    assert assembled._hidden_params["provider_response_model"] == served_model
