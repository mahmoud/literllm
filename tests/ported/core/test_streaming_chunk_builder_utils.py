"""Ported from litellm tests/unit/litellm_core_utils/test_streaming_chunk_builder_utils.py.

litellm's tests reach ``ChunkProcessor`` methods directly; literllm has only
the public ``stream_chunk_builder``, so ``ViaBuilder`` reads the same values
(tool calls, thinking blocks, usage, id) off the response it rebuilds.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import pytest

import literllm
from literllm import stream_chunk_builder
from literllm.providers import anthropic as anthropic_provider
from literllm.types import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Delta,
    Function,
    ModelResponseStream,
    PromptTokensDetails,
    ServerToolUse,
    StreamingChoices,
    Usage,
)

# litellm's wrapper class; literllm has one details class (D4).
PromptTokensDetailsWrapper = PromptTokensDetails


class ViaBuilder:
    """Reads what litellm's ChunkProcessor methods return off stream_chunk_builder's result."""

    def get_combined_tool_content(self, chunks):
        return stream_chunk_builder(list(chunks)).choices[0].message.tool_calls

    def get_combined_thinking_content(self, chunks):
        return stream_chunk_builder(list(chunks)).choices[0].message.thinking_blocks

    def calculate_usage(self, chunks, **_ignored):
        return stream_chunk_builder(list(chunks)).usage

    @staticmethod
    def chunk_id(chunks):
        return stream_chunk_builder([{"choices": [], **c} for c in chunks]).id


class AnthropicConfig:
    """litellm's AnthropicConfig.calculate_usage, as literllm's anthropic provider computes it."""

    def calculate_usage(self, usage_object, reasoning_content=None, **_ignored):
        return anthropic_provider._usage(usage_object, reasoning_content)


def test_get_combined_tool_content():
    chunks = [
        ModelResponseStream(
            id="chatcmpl-8478099a-3724-42c7-9194-88d97ffd254b",
            created=1744771912,
            model="llama-3.3-70b-versatile",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role="assistant",
                        function_call=None,
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_m87w",
                                function=Function(
                                    arguments='{"location": "San Francisco", "unit": "imperial"}',
                                    name="get_current_weather",
                                ),
                                type="function",
                                index=0,
                            )
                        ],
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            stream_options=None,
        ),
        ModelResponseStream(
            id="chatcmpl-8478099a-3724-42c7-9194-88d97ffd254b",
            created=1744771912,
            model="llama-3.3-70b-versatile",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role="assistant",
                        function_call=None,
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_rrns",
                                function=Function(
                                    arguments='{"location": "Tokyo", "unit": "metric"}',
                                    name="get_current_weather",
                                ),
                                type="function",
                                index=1,
                            )
                        ],
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            stream_options=None,
        ),
        ModelResponseStream(
            id="chatcmpl-8478099a-3724-42c7-9194-88d97ffd254b",
            created=1744771912,
            model="llama-3.3-70b-versatile",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role="assistant",
                        function_call=None,
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_0k29",
                                function=Function(
                                    arguments='{"location": "Paris", "unit": "metric"}',
                                    name="get_current_weather",
                                ),
                                type="function",
                                index=2,
                            )
                        ],
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            stream_options=None,
        ),
    ]
    chunk_processor = ViaBuilder()

    tool_calls_list = chunk_processor.get_combined_tool_content(chunks)
    assert tool_calls_list == [
        ChatCompletionMessageToolCall(
            id="call_m87w",
            function=Function(
                arguments='{"location": "San Francisco", "unit": "imperial"}',
                name="get_current_weather",
            ),
            type="function",
        ),
        ChatCompletionMessageToolCall(
            id="call_rrns",
            function=Function(
                arguments='{"location": "Tokyo", "unit": "metric"}',
                name="get_current_weather",
            ),
            type="function",
        ),
        ChatCompletionMessageToolCall(
            id="call_0k29",
            function=Function(
                arguments='{"location": "Paris", "unit": "metric"}',
                name="get_current_weather",
            ),
            type="function",
        ),
    ]


def test_get_combined_thinking_content_preserves_interleaved_blocks():
    base_chunk = {
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-sonnet-4-20250514",
    }

    def make_chunk(**delta_kwargs):
        return ModelResponseStream(
            **base_chunk,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(**delta_kwargs),
                    finish_reason=None,
                )
            ],
        )

    chunks = [
        make_chunk(role="assistant", content=None),
        make_chunk(
            thinking_blocks=[
                {
                    "type": "thinking",
                    "thinking": "Step 1 analysis...",
                    "signature": None,
                }
            ]
        ),
        make_chunk(thinking_blocks=[{"type": "thinking", "thinking": None, "signature": "sig_block1"}]),
        make_chunk(
            thinking_blocks=[
                {
                    "type": "redacted_thinking",
                    "data": "EuoBCoYBGAIi...encrypted...",
                }
            ]
        ),
        make_chunk(
            thinking_blocks=[
                {
                    "type": "thinking",
                    "thinking": "Step 2 analysis...",
                    "signature": None,
                }
            ]
        ),
        make_chunk(thinking_blocks=[{"type": "thinking", "thinking": None, "signature": "sig_block2"}]),
    ]

    thinking_chunks = [chunk for chunk in chunks if chunk["choices"][0]["delta"].get("thinking_blocks")]
    processor = ViaBuilder()
    result = processor.get_combined_thinking_content(thinking_chunks)

    assert result is not None
    assert len(result) == 3
    assert result[0]["type"] == "thinking"
    assert result[0]["thinking"] == "Step 1 analysis..."
    assert result[0]["signature"] == "sig_block1"
    assert result[1]["type"] == "redacted_thinking"
    assert result[1]["data"] == "EuoBCoYBGAIi...encrypted..."
    assert result[2]["type"] == "thinking"
    assert result[2]["thinking"] == "Step 2 analysis..."
    assert result[2]["signature"] == "sig_block2"


def test_get_combined_thinking_content_keeps_signed_block_without_thinking_text():
    chunks: Final = [
        ModelResponseStream(
            id="chatcmpl-123",
            object="chat.completion.chunk",
            created=1234567890,
            model="claude-sonnet-4-20250514",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(thinking_blocks=[{"type": "thinking", "thinking": "", "signature": "sig_only"}]),
                    finish_reason=None,
                )
            ],
        )
    ]

    result: Final = ViaBuilder().get_combined_thinking_content(chunks)

    assert result is not None
    assert [(block["type"], block["thinking"], block["signature"]) for block in result] == [
        ("thinking", "", "sig_only")
    ]


def test_cache_read_input_tokens_retained():
    chunk1 = ModelResponseStream(
        id="chatcmpl-95aabb85-c39f-443d-ae96-0370c404d70c",
        created=1745513206,
        model="claude-3-7-sonnet-20250219",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=5,
            prompt_tokens=11779,
            total_tokens=11784,
            completion_tokens_details=None,
            prompt_tokens_details=PromptTokensDetails(audio_tokens=None, cached_tokens=11775),
            cache_creation_input_tokens=4,
            cache_read_input_tokens=11775,
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-95aabb85-c39f-443d-ae96-0370c404d70c",
        created=1745513207,
        model="claude-3-7-sonnet-20250219",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=None,
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=214,
            prompt_tokens=0,
            total_tokens=214,
            completion_tokens_details=None,
            prompt_tokens_details=PromptTokensDetails(audio_tokens=None, cached_tokens=0),
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )

    # Use dictionaries directly instead of ModelResponseStream
    chunks = [chunk1, chunk2]
    processor = ViaBuilder()

    usage = processor.calculate_usage(
        chunks=chunks,
        model="claude-3-7-sonnet",
        completion_output="",
    )

    assert usage.cache_creation_input_tokens == 4
    assert usage.cache_read_input_tokens == 11775
    assert usage.prompt_tokens_details.cached_tokens == 11775


def test_streaming_preserves_anthropic_1hr_cache_creation_breakdown():
    """
    Anthropic emits the cache-creation TTL breakdown (ephemeral 5m/1h split) only
    on the `message_start` SSE event; the later `message_delta` carries the flat
    cache-creation count but drops the nested `cache_creation` object. Because
    prompt_tokens_details is aggregated last-wins, the breakdown used to be
    clobbered by message_delta, leaving cost calc with no TTL split. It then fell
    back to the 5-minute write rate and undercounted 1-hour cache writes by ~37.5%.

    Reproduces the trace: input=3, cache_creation=50 (all 1h), cache_read=8728.
    Correct cache-write cost is 50 * 6e-06 (1h) = 0.0003, not 50 * 3.75e-06 = 0.0001875.
    """

    config = AnthropicConfig()
    message_start_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 8728,
            "output_tokens": 1,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 50,
            },
        },
        reasoning_content=None,
    )
    message_delta_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 8728,
            "output_tokens": 31,
        },
        reasoning_content=None,
    )
    # Sanity: the delta event genuinely lacks the breakdown - this is the input
    # condition that used to defeat cost calc.
    assert getattr(message_delta_usage.prompt_tokens_details, "cache_creation_token_details", None) is None

    def _usage_chunk(usage, finish_reason):
        return ModelResponseStream(
            id="chatcmpl-1hr-cache",
            created=1745513206,
            model="claude-sonnet-4-6",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=finish_reason,
                    index=0,
                    delta=Delta(content="" if finish_reason is None else None),
                )
            ],
            stream_options={"include_usage": True},
            usage=usage,
        )

    chunks = [
        _usage_chunk(message_start_usage, None),
        _usage_chunk(message_delta_usage, "stop"),
    ]
    usage = ViaBuilder().calculate_usage(
        chunks=chunks, model="claude-sonnet-4-6", completion_output="hi"
    )

    breakdown = getattr(usage.prompt_tokens_details, "cache_creation_token_details", None)
    assert breakdown is not None, "1h/5m cache-creation breakdown lost during aggregation"
    assert breakdown.ephemeral_1h_input_tokens == 50
    assert breakdown.ephemeral_5m_input_tokens == 0
    assert usage.cache_creation_input_tokens == 50
    assert usage.cache_read_input_tokens == 8728


def test_streaming_keeps_cache_creation_breakdown_from_final_chunk():
    """When the final usage chunk itself carries the cache-creation breakdown,
    aggregation must keep that breakdown instead of re-attaching a stale one
    captured from an earlier chunk."""

    config = AnthropicConfig()
    message_start_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 7,
            "cache_read_input_tokens": 0,
            "output_tokens": 1,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 7,
                "ephemeral_1h_input_tokens": 0,
            },
        },
        reasoning_content=None,
    )
    message_delta_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 0,
            "output_tokens": 31,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 50,
            },
        },
        reasoning_content=None,
    )

    def _usage_chunk(usage, finish_reason):
        return ModelResponseStream(
            id="chatcmpl-final-breakdown",
            created=1745513206,
            model="claude-sonnet-4-6",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=finish_reason,
                    index=0,
                    delta=Delta(content="" if finish_reason is None else None),
                )
            ],
            stream_options={"include_usage": True},
            usage=usage,
        )

    chunks = [
        _usage_chunk(message_start_usage, None),
        _usage_chunk(message_delta_usage, "stop"),
    ]
    usage = ViaBuilder().calculate_usage(
        chunks=chunks, model="claude-sonnet-4-6", completion_output="hi"
    )

    breakdown = getattr(usage.prompt_tokens_details, "cache_creation_token_details", None)
    assert breakdown is not None
    assert breakdown.ephemeral_1h_input_tokens == 50
    assert breakdown.ephemeral_5m_input_tokens == 0
    assert usage.cache_creation_input_tokens == 50


def test_stream_chunk_builder_litellm_usage_chunks():
    """
    Validate ChunkProcessor.calculate_usage uses provided usage fields from streaming chunks
    and reconstructs prompt and completion tokens without making any upstream API calls.
    """
    # Prepare two mocked streaming chunks with usage split across them
    chunk1 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513206,
        model="gemini/gemini-2.5-flash-lite",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=50,
            total_tokens=50,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513207,
        model="gemini/gemini-2.5-flash-lite",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=None,
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=27,
            prompt_tokens=0,
            total_tokens=27,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    chunks = [chunk1, chunk2]
    processor = ViaBuilder()

    usage = processor.calculate_usage(chunks=chunks, model="gemini/gemini-2.5-flash-lite", completion_output="")

    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 27
    assert usage.total_tokens == 77


def test_stream_chunk_builder_anthropic_web_search():
    # Prepare two mocked streaming chunks with usage split across them
    chunk1 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513206,
        model="claude-sonnet-4-5-20250929",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=50,
            total_tokens=50,
            completion_tokens_details=None,
            server_tool_use=ServerToolUse(web_search_requests=2),
            prompt_tokens_details=None,
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513207,
        model="claude-sonnet-4-5-20250929",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=None,
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=27,
            prompt_tokens=0,
            total_tokens=27,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    chunks = [chunk1, chunk2]
    processor = ViaBuilder()

    usage = processor.calculate_usage(chunks=chunks, model="claude-sonnet-4-5-20250929", completion_output="")

    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 27
    assert usage.total_tokens == 77
    # server_tool_use must be a ServerToolUse pydantic so downstream cost-calc
    # (which uses attribute access) works. See issue #26153.
    assert isinstance(usage.server_tool_use, ServerToolUse)
    assert usage.server_tool_use.web_search_requests == 2


def test_calculate_usage_carries_google_maps_grounding_requests():
    """
    The Maps grounding counter set on a streamed usage chunk must survive the stream rebuild even
    when a later chunk carries its own prompt_tokens_details, or Maps grounding on streaming
    requests silently bills $0.
    """

    chunk1 = ModelResponseStream(
        id="chatcmpl-maps-usage-0",
        created=1745513207,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="Here"),
                logprobs=None,
            )
        ],
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=15,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(google_maps_grounding_requests=1),
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-maps-usage-0",
        created=1745513207,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=None),
                logprobs=None,
            )
        ],
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=27,
            prompt_tokens=0,
            total_tokens=27,
            prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=0),
        ),
    )

    chunks = [chunk1, chunk2]
    processor = ViaBuilder()

    usage = processor.calculate_usage(chunks=chunks, model="gemini-2.5-flash", completion_output="")

    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1


def test_stream_chunk_builder_accepts_dict_snapshot_chunks():
    chunk1 = ModelResponseStream(
        id="chatcmpl-123",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="Hello ", role="assistant"),
            )
        ],
    )
    chunk2 = ModelResponseStream(
        id="chatcmpl-123",
        created=2,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="world", role=None),
            )
        ],
    )
    chunk1._hidden_params = {"created_at": 1}
    chunk2._hidden_params = {"created_at": 2}

    chunks = []
    for chunk in [chunk2, chunk1]:
        chunk_dict = chunk.model_dump()
        chunk_dict["_hidden_params"] = chunk._hidden_params
        chunks.append(chunk_dict)

    response = stream_chunk_builder(chunks=chunks)
    assert response is not None
    assert response.choices[0].message.content == "Hello world"


def test_stream_chunk_builder_dict_snapshot_preserves_hidden_provider_fields():
    chunk = ModelResponseStream(
        id="chatcmpl-123",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="hi", role="assistant"),
            )
        ],
    )
    chunk_dict = chunk.model_dump()
    chunk_dict["_hidden_params"] = {"provider_specific_fields": {"traffic_type": "default"}}

    response = stream_chunk_builder(chunks=[chunk_dict])
    assert response is not None
    assert response._hidden_params["provider_specific_fields"]["traffic_type"] == "default"


def test_stream_chunk_builder_finds_upstream_provider_in_later_chunk_regression() -> None:
    first: Final = ModelResponseStream(
        id="chatcmpl-provider",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="hello", role="assistant"),
            )
        ],
    )
    later: Final = ModelResponseStream(
        id="chatcmpl-provider",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=" world", role=None),
            )
        ],
    )
    first_hidden_params: Final = {"origin": "first"}
    later_hidden_params: Final = {"upstream_provider": "serving-site-a"}
    chunks: Final = [
        {**first.model_dump(), "_hidden_params": first_hidden_params},
        {**later.model_dump(), "_hidden_params": later_hidden_params},
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response._hidden_params.get("upstream_provider") == "serving-site-a"
    assert first_hidden_params.get("upstream_provider") is None
    assert later_hidden_params.get("upstream_provider") == "serving-site-a"


def test_stream_chunk_builder_preserves_source_provider_metadata_guard() -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-provider",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="hello", role="assistant"),
            )
        ],
    )
    hidden_params: Final = {"upstream_provider": "serving-site-a"}
    chunk_dict: Final = {**chunk.model_dump(), "_hidden_params": hidden_params}

    response: Final = stream_chunk_builder(chunks=[chunk_dict])

    assert response is not None
    assert chunk_dict["_hidden_params"]["upstream_provider"] == "serving-site-a"


def test_cost_field_in_usage_chunks():
    chunk1_usage = Usage(completion_tokens=1, prompt_tokens=10, total_tokens=11)
    chunk1 = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513206,
        model="openrouter/claude",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))],
        usage=chunk1_usage,
    )

    chunk2_usage = Usage(completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.00025)
    chunk2 = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513207,
        model="openrouter/claude",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))],
        usage=chunk2_usage,
    )

    processor = ViaBuilder()
    usage = processor.calculate_usage(chunks=[chunk1, chunk2], model="openrouter/claude", completion_output="Hi")

    assert hasattr(usage, "cost")
    assert usage.cost == 0.00025
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5


def _perplexity_usage_chunk(cost: Mapping[str, float], finish_reason: str | None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-pplx",
        created=1745513206,
        model="sonar",
        choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content="ok"))],
        usage={"prompt_tokens": 26, "completion_tokens": 1, "total_tokens": 27, "cost": dict(cost)},
    )


@pytest.mark.parametrize("provider_key", ["dropped_non_finite_cost", "_dropped_non_finite_cost"])
def test_a_provider_usage_key_named_like_the_dropped_cost_flag_keeps_the_stream_cost(provider_key: str):
    chunk: Final = ModelResponseStream(
        id="chatcmpl-flag-key",
        created=1745513206,
        model="sonar",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="ok"))],
        usage={"prompt_tokens": 26, "completion_tokens": 1, "total_tokens": 27, "cost": 0.00371, provider_key: True},
    )

    response: Final = stream_chunk_builder(chunks=[chunk])

    assert response is not None
    assert getattr(response.usage, "cost", None) == 0.00371


def test_anthropic_speed_and_geo_survive_stream_assembly():
    """Anthropic prices fast mode and non-global regions with a multiplier read off
    ``usage.speed`` / ``usage.inference_geo``. Dropping them while reassembling a stream
    bills streamed fast-mode calls at the standard rate."""

    def _usage(**extra):
        usage = Usage(completion_tokens=100, prompt_tokens=1000, total_tokens=1100)
        for key, value in extra.items():
            setattr(usage, key, value)
        return usage

    def _chunk(usage):
        return ModelResponseStream(
            id="chatcmpl-1",
            created=1745513206,
            model="claude-opus-4-8",
            choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="Hi"))],
            usage=usage,
        )

    fast_chunk = _chunk(_usage(speed="fast", inference_geo="global"))
    fast_usage = ViaBuilder().calculate_usage(
        chunks=[fast_chunk], model="claude-opus-4-8", completion_output="Hi"
    )
    standard_chunk = _chunk(_usage(inference_geo="global"))
    standard_usage = ViaBuilder().calculate_usage(
        chunks=[standard_chunk], model="claude-opus-4-8", completion_output="Hi"
    )

    assert fast_usage.speed == "fast"
    assert fast_usage.inference_geo == "global"
    assert getattr(standard_usage, "speed", None) is None

    fast_cost = sum(literllm.cost_per_token(model="claude-opus-4-8", usage_object=fast_usage))
    standard_cost = sum(literllm.cost_per_token(model="claude-opus-4-8", usage_object=standard_usage))
    assert fast_cost == pytest.approx(standard_cost * 2.0)


def test_pricing_fields_take_last_reported_value_across_stream_chunks():
    def _chunk(usage: Usage | None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-1",
            created=1745513206,
            model="claude-opus-4-8",
            choices=[StreamingChoices(index=0, delta=Delta(content="Hi"))],
            usage=usage,
        )

    first_usage: Final = Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11)
    first_usage.speed = "fast"
    first_usage.inference_geo = "us"
    last_usage: Final = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    last_usage.inference_geo = "eu"
    chunks: Final = [_chunk(first_usage), _chunk(None), _chunk(last_usage), _chunk(None)]

    usage: Final = ViaBuilder().calculate_usage(
        chunks=chunks, model="claude-opus-4-8", completion_output="HiHiHiHi"
    )

    assert usage.speed == "fast"
    assert usage.inference_geo == "eu"
    assert usage.completion_tokens == 5


def test_prompt_tokens_details_survive_later_usage_chunk_without_details():
    """Regression for #34801: a trailing usage chunk that omits
    `prompt_tokens_details` must not wipe the OpenAI cache-read/cache-write split,
    otherwise those tokens get re-priced at the uncached input rate."""

    chunk_with_details = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513206,
        model="openai/gpt-5.6-sol",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))],
        usage=Usage(
            prompt_tokens=6017,
            completion_tokens=4,
            total_tokens=6021,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=6004, cache_write_tokens=10),
        ),
    )
    chunk_without_details = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513207,
        model="openai/gpt-5.6-sol",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))],
        usage=Usage(prompt_tokens=6017, completion_tokens=4, total_tokens=6021),
    )

    chunks = [chunk_with_details, chunk_without_details]
    usage = ViaBuilder().calculate_usage(
        chunks=chunks, model="openai/gpt-5.6-sol", completion_output="Hi"
    )

    assert usage.prompt_tokens == 6017
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 6004
    assert usage.prompt_tokens_details.cache_write_tokens == 10


def _tool_call_delta_chunk(tool_call: dict[str, object] | ChatCompletionDeltaToolCall) -> dict[str, object]:
    return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}


def _choice_tool_call_delta_chunk(choice_index: int, tool_call: dict[str, object]) -> dict[str, object]:
    return {"choices": [{"index": choice_index, "delta": {"tool_calls": [tool_call]}}]}


def test_get_combined_tool_content_joins_many_dict_shaped_argument_fragments_in_order():
    processor = ViaBuilder()
    first_fragments = [f"a{i};" for i in range(300)]
    second_fragments = [f"b{i};" for i in range(300)]
    header_chunks = [
        _tool_call_delta_chunk({"index": 0, "id": "call_a", "type": "function", "function": {"name": "tool_a"}}),
        _tool_call_delta_chunk({"index": 1, "id": "call_b", "type": "function", "function": {"name": "tool_b"}}),
        _tool_call_delta_chunk({"index": 2, "id": "call_c", "type": "function", "function": {"name": "tool_c"}}),
    ]
    fragment_chunks = [
        _tool_call_delta_chunk({"index": index, "function": {"arguments": fragment}})
        for first, second in zip(first_fragments, second_fragments)
        for index, fragment in ((0, first), (1, second))
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == ["call_a", "call_b", "call_c"]
    assert combined[0].function.name == "tool_a"
    assert combined[0].function.arguments == "".join(first_fragments)
    assert combined[1].function.name == "tool_b"
    assert combined[1].function.arguments == "".join(second_fragments)
    assert combined[2].function.arguments == "{}"


def test_get_combined_tool_content_joins_fragments_across_many_parallel_tool_calls():
    processor = ViaBuilder()
    indexes = range(40)
    header_chunks = [
        _tool_call_delta_chunk(
            {"index": index, "id": f"call_{index}", "type": "function", "function": {"name": f"tool_{index}"}}
        )
        for index in indexes
    ]
    fragment_chunks = [
        _tool_call_delta_chunk({"index": index, "function": {"arguments": f"{index}.{position};"}})
        for position in range(5)
        for index in indexes
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == [f"call_{index}" for index in indexes]
    for index, tool_call in zip(indexes, combined):
        assert tool_call.function.arguments == "".join(f"{index}.{position};" for position in range(5))


def test_get_combined_tool_content_joins_many_object_shaped_argument_fragments_in_order():
    processor = ViaBuilder()
    first_fragments = [f"x{i}|" for i in range(300)]
    second_fragments = [f"y{i}|" for i in range(300)]
    header_chunks = [
        _tool_call_delta_chunk(
            ChatCompletionDeltaToolCall(
                id="call_x", type="function", index=0, function=Function(name="tool_x", arguments="")
            )
        ),
        _tool_call_delta_chunk(
            ChatCompletionDeltaToolCall(
                id="call_y", type="function", index=1, function=Function(name="tool_y", arguments="")
            )
        ),
    ]
    fragment_chunks = [
        _tool_call_delta_chunk(ChatCompletionDeltaToolCall(index=index, function=Function(arguments=fragment)))
        for first, second in zip(first_fragments, second_fragments)
        for index, fragment in ((0, first), (1, second))
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == ["call_x", "call_y"]
    assert combined[0].function.name == "tool_x"
    assert combined[0].function.arguments == "".join(first_fragments)
    assert combined[1].function.name == "tool_y"
    assert combined[1].function.arguments == "".join(second_fragments)


def _reasoning_stream_chunk() -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-reasoning",
        model="claude-opus-4-8",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="10", role="assistant"))],
    )


def _openai_chunk(choices: Sequence[Mapping[str, object]], usage: Mapping[str, int] | None = None) -> dict[str, object]:
    base: Final = {
        "id": "chatcmpl-lit6552",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-5.4-mini",
        "choices": list(choices),
    }
    return base if usage is None else {**base, "usage": dict(usage)}


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([_openai_chunk(choices=[]), _openai_chunk(choices=[])], id="all_empty_choices_dicts"),
        pytest.param(
            [ModelResponseStream(model="gpt-5.4-mini", choices=[]) for _ in range(2)],
            id="all_empty_choices_objects",
        ),
    ],
)
def test_stream_chunk_builder_survives_all_empty_choices(chunks: Sequence[object]) -> None:
    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].finish_reason == "stop"


def test_stream_chunk_builder_keeps_usage_from_usage_only_frames() -> None:
    usage_frame: Final = _openai_chunk(
        choices=[], usage={"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}
    )

    response: Final = stream_chunk_builder(chunks=[usage_frame])

    assert response is not None
    assert response.choices[0].message.role == "assistant"
    assert response.usage.prompt_tokens == 10
    assert response.usage.total_tokens == 10


@pytest.mark.parametrize(
    "delta",
    [pytest.param({"content": "Hi"}, id="delta_without_role"), pytest.param({}, id="empty_delta")],
)
def test_stream_chunk_builder_defaults_role_when_delta_omits_it(delta: Mapping[str, str]) -> None:
    chunks: Final = [
        _openai_chunk(choices=[{"index": 0, "delta": dict(delta), "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]),
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].message.content == delta.get("content", "") + "!"
    assert response.choices[0].finish_reason == "stop"


def test_stream_chunk_builder_reads_role_from_first_frame_with_choices() -> None:
    chunks: Final = [
        _openai_chunk(choices=[]),
        _openai_chunk(choices=[{"index": 0, "delta": {"role": "user", "content": "Hi"}, "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].message.role == "user"
    assert response.choices[0].message.content == "Hi"


def _fail_prompt_token_count() -> int:
    raise AssertionError("prompt tokens must come from the usage chunk, not the tokenizer")


@pytest.mark.parametrize(
    ("message_delta_usage", "expected_cache_creation", "expected_cache_read"),
    [
        (
            {
                "input_tokens": 2,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 58352,
                "output_tokens": 408,
            },
            0,
            58352,
        ),
        ({"output_tokens": 408}, 58352, 0),
        ({"input_tokens": 2, "output_tokens": 408}, 58352, 0),
    ],
    ids=["delta_restates_cache_counts", "delta_reports_output_only", "delta_reports_input_and_output_only"],
)
def test_anthropic_stream_usage_takes_cache_counts_from_last_event_that_reports_them(
    message_delta_usage: Mapping[str, int], expected_cache_creation: int, expected_cache_read: int
) -> None:
    iterator: Final = anthropic_provider.ChatStream("claude-sonnet-4-5", messages=[], params={})
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {
                    "input_tokens": 2,
                    "cache_creation_input_tokens": 58352,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 1,
                },
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": dict(message_delta_usage)},
        {"type": "message_stop"},
    )

    response: Final = stream_chunk_builder(
        chunks=[iterator.parse(event) for event in events],
        messages=[{"role": "user", "content": "hi"}],
    )

    assert response.usage.cache_creation_input_tokens == expected_cache_creation
    assert response.usage.cache_read_input_tokens == expected_cache_read
    assert response.usage.prompt_tokens == 58354
    assert response.usage.prompt_tokens_details.cache_creation_tokens == expected_cache_creation
    assert response.usage.prompt_tokens_details.cached_tokens == expected_cache_read
    assert (
        response.usage.prompt_tokens
        - response.usage.cache_read_input_tokens
        - response.usage.cache_creation_input_tokens
        == 2
    )


_ZERO_USAGE_TEXT_CHUNKS: Final = (
    _openai_chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]),
    _openai_chunk(choices=[{"index": 0, "delta": {"content": " there"}, "finish_reason": None}]),
    _openai_chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
)


@pytest.mark.parametrize(
    "reported",
    [
        pytest.param({"prompt_tokens": 0, "completion_tokens": 17, "total_tokens": 17}, id="zero_prompt"),
        pytest.param({"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}, id="zero_completion"),
        pytest.param({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, id="all_zero"),
    ],
)
def test_calculate_usage_keeps_an_explicit_provider_zero(reported: Mapping[str, int]) -> None:
    chunks: Final = [*_ZERO_USAGE_TEXT_CHUNKS, _openai_chunk(choices=[], usage=reported)]

    usage: Final = ViaBuilder().calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="Hi there",
        messages=[{"role": "user", "content": "hi"}],
        count_prompt_tokens=lambda: 999,
    )

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        reported["prompt_tokens"],
        reported["completion_tokens"],
        reported["prompt_tokens"] + reported["completion_tokens"],
    )


def test_stream_chunk_builder_keeps_an_explicit_zero_prompt_count_end_to_end() -> None:
    reported: Final = {"prompt_tokens": 0, "completion_tokens": 17, "total_tokens": 17}
    chunks: Final = [*_ZERO_USAGE_TEXT_CHUNKS, _openai_chunk(choices=[], usage=reported)]

    response: Final = stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])

    assert response is not None
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (0, 17, 17)


def test_calculate_usage_keeps_a_reported_count_over_a_later_chunks_zero() -> None:
    chunks: Final = [
        _openai_chunk(
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}],
            usage={"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
        ),
        _openai_chunk(
            choices=[{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 0, "completion_tokens": 17, "total_tokens": 17},
        ),
    ]

    usage: Final = ViaBuilder().calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="Hi there",
        count_prompt_tokens=lambda: 999,
    )

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (5, 17, 22)


def _tier_chunk(content: str, service_tier: str | None, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-tier",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content=content, role=None))],
        **({"service_tier": service_tier} if service_tier is not None else {}),
    )


def test_stream_chunk_builder_records_the_last_service_tier_the_provider_stamped():
    chunks = [
        _tier_chunk("Hel", "auto"),
        _tier_chunk("lo", None),
        _tier_chunk("", "default", finish_reason="stop"),
    ]

    response = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.model_dump()["service_tier"] == "default"


def test_stream_chunk_builder_omits_service_tier_when_no_chunk_carried_one():
    response = stream_chunk_builder(chunks=[_tier_chunk("Hi", None, finish_reason="stop")])

    assert response is not None
    assert "service_tier" not in response.model_dump()


def _legacy_stream_chunk(
    model: str,
    *,
    content: str | None = None,
    tool_calls: tuple[ChatCompletionDeltaToolCall, ...] = (),
    usage: Usage | None = None,
    finish_reason: str | None = None,
) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-legacy",
        created=1,
        model=model,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=finish_reason,
                index=0,
                delta=Delta(content=content, role="assistant", tool_calls=list(tool_calls)),
            )
        ],
        usage=usage,
    )


def test_stream_chunk_builder_empty_initial_chunk() -> None:
    chunks: Final = ({"id": ""}, {"id": "1"}, {"id": "1"})

    assert ViaBuilder.chunk_id(chunks) == "1"


def test_stream_chunk_builder_litellm_empty_chunks() -> None:
    with pytest.raises(literllm.APIError):
        stream_chunk_builder(chunks=None)

    assert stream_chunk_builder(chunks=[]) is None


def test_stream_chunk_builder_litellm_mixed_calls() -> None:
    chunks: Final = (
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            content="To answer your question, ",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="call_sql",
                    index=0,
                    type="function",
                    function=Function(
                        name="sql_query",
                        arguments='{"query": "SELECT COUNT(*) FROM users;"}',
                    ),
                ),
            ),
        ),
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            content="I will run a query.",
            finish_reason="stop",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].message.content == "To answer your question, I will run a query."
    assert [tool_call.model_dump() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "function": {
                "arguments": '{"query": "SELECT COUNT(*) FROM users;"}',
                "name": "sql_query",
            },
            "id": "call_sql",
            "type": "function",
        }
    ]


def _openai_sse(*chunks: Mapping[str, object]) -> str:
    events: Final = tuple(
        f"data: {json.dumps({'id': 'chatcmpl-legacy', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'gpt-4.1-mini', **chunk})}\n\n"
        for chunk in chunks
    )
    return "".join(events) + "data: [DONE]\n\n"


def _complete_streamed_openai_response(wire, sse_body: str) -> literllm.ModelResponse:
    # litellm's complete_response=True rebuilds the stream with stream_chunk_builder.
    events = [line[len("data: "):] for line in sse_body.split("\n\n") if line.startswith("data: ")]
    wire.reply(sse=events)
    chunks = list(
        literllm.completion(
            model="openai/gpt-4.1-mini",
            messages=[{"role": "user", "content": "What's the weather like in Boston?"}],
            api_key="sk-test",
            api_base=wire.url + "/v1",
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    return stream_chunk_builder(chunks)


def test_stream_chunk_builder_litellm_tool_call(wire) -> None:
    response: Final = _complete_streamed_openai_response(
        wire,
        _openai_sse(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_weather",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city":'},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Boston"}'}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}},
        ),
    )

    assert [tool_call.model_dump() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "function": {"arguments": '{"city":"Boston"}', "name": "get_weather"},
            "id": "call_weather",
            "type": "function",
        }
    ]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (5, 3, 8)


def test_stream_chunk_builder_multiple_tool_calls() -> None:
    def tool_call_chunk(
        *tool_calls: ChatCompletionDeltaToolCall, finish_reason: str | None = None
    ) -> ModelResponseStream:
        return _legacy_stream_chunk("openai/gpt-4o", tool_calls=tool_calls, finish_reason=finish_reason)

    chunks: Final = (
        tool_call_chunk(
            ChatCompletionDeltaToolCall(
                id="call_exp", index=0, type="function", function=Function(name="exponentiate", arguments="")
            )
        ),
        tool_call_chunk(ChatCompletionDeltaToolCall(index=0, function=Function(arguments='{"base": 3, '))),
        tool_call_chunk(
            ChatCompletionDeltaToolCall(
                id="call_add", index=1, type="function", function=Function(name="add", arguments="")
            )
        ),
        tool_call_chunk(ChatCompletionDeltaToolCall(index=0, function=Function(arguments='"exponent": 5}'))),
        tool_call_chunk(
            ChatCompletionDeltaToolCall(index=1, function=Function(arguments='{"x": 1, "y": 2}')),
            finish_reason="tool_calls",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].finish_reason == "tool_calls"
    assert [tool_call.model_dump() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "function": {"arguments": '{"base": 3, "exponent": 5}', "name": "exponentiate"},
            "id": "call_exp",
            "type": "function",
        },
        {"function": {"arguments": '{"x": 1, "y": 2}', "name": "add"}, "id": "call_add", "type": "function"},
    ]


def test_grok_bug() -> None:
    chunks: Final = (
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="call_weather",
                    index=0,
                    type="function",
                    function=Function(name="get_weather", arguments='{"location":'),
                ),
            ),
        ),
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    index=0,
                    type="function",
                    function=Function(arguments='"Boston"}'),
                ),
            ),
            finish_reason="tool_calls",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"location": "Boston"}


def _openai_audio_stream_chunk(delta: Mapping[str, object], finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        **{
            "id": "chatcmpl-audio",
            "created": 1,
            "model": "gpt-audio-1.5",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": dict(delta), "finish_reason": finish_reason, "logprobs": None}],
        }
    )


@pytest.mark.parametrize("choice_text", ["Hi", None])
def test_stream_chunk_builder_keeps_dumped_chat_chunks_with_a_choice_text_on_the_chat_path(
    choice_text: str | None,
) -> None:

    def dumped_chunk(content: str, finish_reason: str | None) -> dict[str, object]:
        return ModelResponseStream(
            id="chatcmpl-1",
            object="chat.completion.chunk",
            created=1,
            model="my-model",
            choices=[
                {
                    "index": 0,
                    "text": choice_text,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                    "logprobs": None,
                }
            ],
        ).model_dump()

    response: Final = literllm.stream_chunk_builder(chunks=[dumped_chunk("Hi", None), dumped_chunk(" there", "stop")])

    assert isinstance(response, literllm.ModelResponse)
    assert response.choices[0].message.content == "Hi there"
    assert response.choices[0].finish_reason == "stop"


def _text_completion_chunk(*choices: dict[str, object]) -> dict[str, object]:
    return {"id": "cmpl-1", "object": "text_completion", "created": 1, "model": "my-model", "choices": list(choices)}


def _text_choice(
    index: int, text: str, offset: int, top_logprobs: list[dict[str, float]] | None, finish_reason: str | None = None
) -> dict[str, object]:
    return {
        "text": text,
        "index": index,
        "logprobs": {"tokens": [text], "token_logprobs": [-0.5], "top_logprobs": top_logprobs, "text_offset": [offset]},
        "finish_reason": finish_reason,
    }


def test_stream_chunk_builder_keeps_reasoning_items_on_text_only_replies():

    reasoning_items: Final[list[dict[str, object]]] = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc_1"}
    ]
    chunks: Final = [
        ModelResponseStream(
            id="chatcmpl-rs",
            created=1,
            model="gpt-5.5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(content="Hello", role="assistant"),
                )
            ],
        ),
        ModelResponseStream(
            id="chatcmpl-rs",
            created=1,
            model="gpt-5.5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason="stop",
                    index=0,
                    delta=Delta(content=" world", role="assistant", reasoning_items=reasoning_items),
                )
            ],
        ),
    ]

    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    assert response.choices[0].message.content == "Hello world"
    assert response.choices[0].message.reasoning_items == reasoning_items


def _vllm_chat_chunk(index: int, content: str, finish_reason: str | None = None, **fields: object) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-1",
        created=1,
        model="qwen3",
        choices=[StreamingChoices(index=index, delta=Delta(content=content), finish_reason=finish_reason, **fields)],
    )


def _google_reason_stream(final_choice_fields: Mapping[str, object]) -> tuple[ModelResponseStream, ...]:
    return (
        ModelResponseStream(
            id="chatcmpl-google-reason",
            created=1,
            model="gemini-3.8-flash",
            choices=[StreamingChoices(index=0, delta=Delta(content="Waves fold ", role="assistant"))],
        ),
        ModelResponseStream(
            id="chatcmpl-google-reason",
            created=2,
            model="gemini-3.8-flash",
            choices=[StreamingChoices(index=0, delta=Delta(content="silver light."))],
        ),
        ModelResponseStream(
            id="chatcmpl-google-reason",
            created=3,
            model="gemini-3.8-flash",
            choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="content_filter", **final_choice_fields)],
        ),
    )


def _as_received(chunks: Sequence[ModelResponseStream], over_http: bool) -> tuple[object, ...]:
    return tuple(chunk.model_dump(exclude_none=True) if over_http else chunk for chunk in chunks)


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
@pytest.mark.parametrize(
    "reason_fields",
    [
        pytest.param({"native_finish_reason": "SAFETY"}, id="finish_reason"),
        pytest.param({"block_reason": "PROHIBITED_CONTENT"}, id="block_reason"),
    ],
)
def test_stream_chunk_builder_keeps_the_final_choices_provider_specific_fields(
    over_http: bool, reason_fields: Mapping[str, str]
) -> None:
    chunks: Final = _as_received(_google_reason_stream({"provider_specific_fields": dict(reason_fields)}), over_http)

    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    assert response.choices[0].message.content == "Waves fold silver light."
    assert response.choices[0].finish_reason == "content_filter"
    assert getattr(response.choices[0], "provider_specific_fields", None) == reason_fields


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
def test_stream_chunk_builder_adds_no_choice_provider_specific_fields_when_no_chunk_carries_them(
    over_http: bool,
) -> None:
    response: Final = stream_chunk_builder(chunks=list(_as_received(_google_reason_stream({}), over_http)))

    assert response is not None
    assert response.choices[0].message.content == "Waves fold silver light."
    assert response.choices[0].finish_reason == "content_filter"
    assert getattr(response.choices[0], "provider_specific_fields", None) is None


_TWO_CHOICE_REASON_FIELDS: Final[Mapping[int, Mapping[str, str]]] = {
    0: {"native_finish_reason": "STOP"},
    1: {"native_finish_reason": "SAFETY"},
}


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
def test_stream_chunk_builder_keeps_the_last_chunks_provider_specific_fields(over_http: bool) -> None:
    chunks: Final = (
        ModelResponseStream(
            id="chatcmpl-later-reason",
            created=1,
            model="gemini-3.8-flash",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Waves fold ", role="assistant"),
                    provider_specific_fields={"native_finish_reason": "CONTINUATION"},
                )
            ],
        ),
        *_google_reason_stream({"provider_specific_fields": {"native_finish_reason": "SAFETY"}})[1:],
    )

    response: Final = stream_chunk_builder(chunks=list(_as_received(chunks, over_http)))

    assert response is not None
    assert getattr(response.choices[0], "provider_specific_fields", None) == {"native_finish_reason": "SAFETY"}


def test_sort_chunks_handles_dict_hidden_params_created_at():
    chunks = [
        {
            "id": "chunk_2",
            "object": "chat.completion.chunk",
            "created": 2,
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "b"}}],
            "_hidden_params": {"created_at": 2},
        },
        {
            "id": "chunk_1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "a"}}],
            "_hidden_params": {"created_at": 1},
        },
    ]

    # litellm sorts the snapshots by created_at; the rebuilt reply shows the order.
    response = stream_chunk_builder(chunks)
    assert response.id == "chunk_1"
    assert response.choices[0].message.content == "ab"


def test_get_combined_tool_content_custom_tool_call():

    processor = ViaBuilder()
    tool_call_chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_TBs",
                                "type": "custom",
                                "custom": {"name": "ApplyPatch", "input": ""},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "custom": {"input": "*** Begin Patch\n"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "custom": {"input": "*** End Patch\n"}}]}}]},
    ]
    combined = processor.get_combined_tool_content(tool_call_chunks)
    assert len(combined) == 1
    assert combined[0].type == "custom"  # litellm: ChatCompletionMessageCustomToolCall
    assert combined[0].model_dump() == {
        "id": "call_TBs",
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch\n*** End Patch\n"},
    }


def test_get_combined_tool_content_custom_tool_call_without_type_field():
    """Delta coercion classifies a tool-call chunk as custom from its ``custom`` payload
    alone (``type`` may never arrive on any chunk). The assembler must use the same
    evidence; requiring ``type == "custom"`` dropped the whole tool call from the
    combined message (it matched neither the custom nor the function branch)."""

    processor = ViaBuilder()
    tool_call_chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_TBs",
                                "custom": {"name": "ApplyPatch", "input": "*** Begin"},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "custom": {"input": " Patch"}}]}}]},
    ]
    combined = processor.get_combined_tool_content(tool_call_chunks)
    assert len(combined) == 1
    assert combined[0].type == "custom"  # litellm: ChatCompletionMessageCustomToolCall
    assert combined[0].model_dump() == {
        "id": "call_TBs",
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch"},
    }


def test_get_combined_tool_content_joins_many_custom_tool_input_fragments_in_order():
    from types import SimpleNamespace


    processor = ViaBuilder()
    dict_fragments = [f"d{i}," for i in range(200)]
    object_fragments = [f"o{i}," for i in range(200)]
    header_chunks = [
        _tool_call_delta_chunk({"index": 0, "id": "call_d", "type": "custom", "custom": {"name": "apply_patch"}}),
        _tool_call_delta_chunk(
            SimpleNamespace(index=1, id="call_o", type="custom", custom=SimpleNamespace(name="run_script", input=""))
        ),
    ]
    fragment_chunks = [
        _tool_call_delta_chunk(tool_call)
        for dict_fragment, object_fragment in zip(dict_fragments, object_fragments)
        for tool_call in (
            {"index": 0, "custom": {"input": dict_fragment}},
            SimpleNamespace(index=1, custom=SimpleNamespace(input=object_fragment)),
        )
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == ["call_d", "call_o"]
    assert combined[0].type == "custom"  # litellm: ChatCompletionMessageCustomToolCall
    assert combined[0].custom.name == "apply_patch"
    assert combined[0].custom.input == "".join(dict_fragments)
    assert combined[1].type == "custom"  # litellm: ChatCompletionMessageCustomToolCall
    assert combined[1].custom.name == "run_script"
    assert combined[1].custom.input == "".join(object_fragments)


def test_stream_chunk_builder_litellm_tool_call_regular_message(wire) -> None:
    response: Final = _complete_streamed_openai_response(
        wire,
        _openai_sse(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "there."}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
        ),
    )

    assert response.choices[0].message.content == "Hello there."
    assert response.choices[0].message.tool_calls is None
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (4, 2, 6)
    assert response._hidden_params["custom_llm_provider"] == "openai"
