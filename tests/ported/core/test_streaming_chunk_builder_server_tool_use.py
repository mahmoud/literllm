"""Ported from litellm tests/unit/litellm_core_utils/test_streaming_chunk_builder_server_tool_use.py."""

from literllm import ServerToolUse, stream_chunk_builder
from literllm.types import Delta, ModelResponseStream, StreamingChoices, Usage


def _make_text_chunk(text: str) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-test-26153",
        created=1700000000,
        model="claude-3-haiku-20240307",
        object="chat.completion.chunk",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(role="assistant", content=text))],
    )


def _make_finish_chunk_with_usage_dict_server_tool_use() -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-test-26153",
        created=1700000000,
        model="claude-3-haiku-20240307",
        object="chat.completion.chunk",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta())],
        usage=Usage(prompt_tokens=42, completion_tokens=11, total_tokens=53, server_tool_use={"web_search_requests": 3}),
    )


def test_stream_chunk_builder_coerces_server_tool_use_to_pydantic():
    chunks = [
        _make_text_chunk("Otters "),
        _make_text_chunk("are great."),
        _make_finish_chunk_with_usage_dict_server_tool_use(),
    ]
    rebuilt = stream_chunk_builder(chunks)
    assert rebuilt is not None
    server_tool_use = rebuilt.usage.server_tool_use
    assert server_tool_use is not None
    assert isinstance(server_tool_use, ServerToolUse)
    assert server_tool_use.web_search_requests == 3
