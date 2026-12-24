"""litellm's ``ModelResponseIterator.chunk_parser`` is literllm's ``ChatStream.feed``,
which puts the finish reason in a chunk of its own after the content."""

import json

from literllm.providers.gemini import ChatStream


def _feed(stream, chunk):
    return stream.feed("data: " + json.dumps(chunk))


def test_streaming_tool_call_finish_reason_is_tool_calls():
    stream = ChatStream("gemini-2.5-flash")
    out1 = _feed(stream, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_current_weather", "args": {"location": "Boston, MA"}}}], "role": "model"}, "index": 0}]})
    assert len(out1) == 1 and len(out1[0].choices) == 1
    assert out1[0].choices[0].delta.tool_calls is not None
    assert out1[0].choices[0].finish_reason is None
    assert stream.seen_tool_calls is True
    out2 = _feed(stream, {"candidates": [{"finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "totalTokenCount": 70}})
    assert len(out2) == 1 and len(out2[0].choices) == 1
    assert out2[0].choices[0].finish_reason == "tool_calls"


def test_streaming_no_tool_calls_finish_reason_is_stop():
    stream = ChatStream("gemini-2.5-flash")
    out1 = _feed(stream, {"candidates": [{"content": {"parts": [{"text": "Hello! How can I help?"}], "role": "model"}, "index": 0}]})
    assert len(out1[0].choices) == 1
    assert stream.seen_tool_calls is False
    out2 = _feed(stream, {"candidates": [{"finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18}})
    assert len(out2[0].choices) == 1
    assert out2[0].choices[0].finish_reason == "stop"


def test_streaming_multiple_tool_calls_finish_reason():
    stream = ChatStream("gemini-2.5-flash")
    out1 = _feed(stream, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"location": "NYC"}}}, {"functionCall": {"name": "get_time", "args": {"timezone": "EST"}}}], "role": "model"}, "index": 0}]})
    assert out1
    assert stream.seen_tool_calls is True
    out2 = _feed(stream, {"candidates": [{"finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 30, "totalTokenCount": 80}})
    assert len(out2[0].choices) == 1
    assert out2[0].choices[0].finish_reason == "tool_calls"


def test_streaming_content_filter_finish_reason_preserved():
    stream = ChatStream("gemini-2.5-flash")
    out = _feed(stream, {"candidates": [{"finishReason": "SAFETY", "index": 0}]})
    assert len(out) == 1 and len(out[0].choices) == 1
    assert out[0].choices[0].finish_reason == "content_filter"


def test_streaming_tool_call_finish_reason_with_empty_content_in_final_chunk():
    stream = ChatStream("gemini-2.5-flash")
    out1 = _feed(stream, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"location": "San Francisco"}}}], "role": "model"}, "index": 0}]})
    assert out1[0].choices[0].delta.tool_calls is not None
    out2 = _feed(stream, {"candidates": [{"content": {"parts": [{"text": ""}], "role": "model"}, "finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "totalTokenCount": 70}})
    assert len(out2) == 1 and len(out2[0].choices) == 1
    assert out2[0].choices[0].finish_reason == "tool_calls"


def test_streaming_metadata_only_chunk_does_not_yield_empty_choices():
    # litellm yields one empty-delta choice for a grounding-only chunk; literllm yields
    # no chunk at all. Either way no chunk with an empty ``choices`` reaches the caller.
    stream = ChatStream("gemini-2.5-flash")
    out = _feed(stream, {"candidates": [{"index": 0, "groundingMetadata": {"webSearchQueries": ["weather boston"]}}]})
    for chunk in out:
        assert len(chunk.choices) == 1
        assert chunk.choices[0].finish_reason is None
        assert chunk.choices[0].delta.content is None
