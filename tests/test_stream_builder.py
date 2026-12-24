"""stream_chunk_builder edge cases. Expected values are litellm 1.113.3's for the same chunks."""

from __future__ import annotations

import literllm

BASE = {"id": "chatcmpl-1", "created": 1700000000, "model": "gpt-4o-mini", "object": "chat.completion.chunk"}


def chunk(delta=None, finish=None, usage=None, **top):
    fields = {**BASE, **top}
    fields["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if delta is not None or finish else []
    if usage is not None:
        fields["usage"] = usage
    return literllm.ModelResponseStream(**fields)


def test_empty_list_is_none():
    assert literllm.stream_chunk_builder([]) is None


def test_plain_text_fills_zero_reasoning_tokens():
    response = literllm.stream_chunk_builder(
        [
            chunk({"role": "assistant", "content": "Hel"}),
            chunk({"content": "lo"}, "stop", usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}),
        ]
    )
    message = response.choices[0].message
    assert (message.content, message.role, response.choices[0].finish_reason) == ("Hello", "assistant", "stop")
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (10, 2, 12)
    details = response.usage.completion_tokens_details
    assert (details.reasoning_tokens, details.text_tokens) == (0, 2)


def test_only_empty_content_rebuilds_to_empty_string():
    response = literllm.stream_chunk_builder(
        [chunk({"role": "assistant", "content": ""}), chunk({"content": ""}, "stop")]
    )
    assert response.choices[0].message.content == ""


def test_tool_calls_assemble_by_index():
    response = literllm.stream_chunk_builder(
        [
            chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
                    ],
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
            chunk({"tool_calls": [{"index": 1, "id": "call_b", "type": "function", "function": {"name": "get_time"}}]}),
            chunk({}, "tool_calls", usage={"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}),
        ]
    )
    message = response.choices[0].message
    assert message.content is None
    assert [(t.id, t.function.name, t.function.arguments) for t in message.tool_calls] == [
        ("call_a", "get_weather", '{"city":"Paris"}'),
        # no argument fragments: litellm writes "{}"
        ("call_b", "get_time", "{}"),
    ]
    assert response.choices[0].finish_reason == "tool_calls"
    # a tool-call stream is not plain text, so no reasoning count is filled in
    assert response.usage.completion_tokens_details is None


def test_tool_call_keeps_provider_specific_fields():
    response = literllm.stream_chunk_builder(
        [
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "f", "arguments": '{"a":1}'},
                            "provider_specific_fields": {"thought_signature": "abc"},
                        }
                    ]
                }
            ),
            chunk({}, "stop"),
        ]
    )
    assert response.choices[0].message.tool_calls[0].provider_specific_fields == {"thought_signature": "abc"}


def test_thinking_blocks_merge_until_the_signature():
    response = literllm.stream_chunk_builder(
        [
            chunk({"role": "assistant", "reasoning_content": "Let me", "thinking_blocks": [{"type": "thinking", "thinking": "Let me"}]}),
            chunk({"reasoning_content": " think", "thinking_blocks": [{"type": "thinking", "thinking": " think"}]}),
            chunk({"thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "sig123"}]}),
            chunk({"content": "Answer"}),
            chunk(
                {},
                "stop",
                usage={
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            ),
        ]
    )
    message = response.choices[0].message
    assert message.content == "Answer"
    assert message.reasoning_content == "Let me think"
    assert message.thinking_blocks == [{"type": "thinking", "thinking": "Let me think", "signature": "sig123"}]
    assert response.usage.completion_tokens_details.reasoning_tokens == 12


def test_usage_carries_cache_tokens_and_server_tool_use():
    response = literllm.stream_chunk_builder(
        [
            chunk({"role": "assistant", "content": "x"}),
            chunk(
                {},
                "stop",
                usage={
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 7,
                    "server_tool_use": {"web_search_requests": 2},
                },
            ),
        ]
    )
    details = response.usage.prompt_tokens_details
    assert (details.cached_tokens, details.cache_write_tokens) == (5, 7)
    assert response.usage.server_tool_use.web_search_requests == 2


def test_response_fields_come_from_the_chunks():
    response = literllm.stream_chunk_builder(
        [
            chunk({"role": "assistant", "content": "x"}, service_tier="default"),
            chunk({}, "length", system_fingerprint="fp_1", service_tier="priority", model="gpt-4o-mini-2024-07-18"),
        ]
    )
    # the first chunk's created and fingerprint, the first model that differs
    # from the first chunk's, the last service tier
    assert (response.id, response.created, response.system_fingerprint) == ("chatcmpl-1", 1700000000, None)
    assert response.model == "gpt-4o-mini-2024-07-18"
    assert response.service_tier == "priority"
    assert response.choices[0].finish_reason == "length"
