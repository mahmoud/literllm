"""litellm ``llms/vertex_ai/gemini/test_vertex_ai_gemini_transformation.py`` over literllm's Gemini
provider through ``_shim`` (litellm's helper names); Vertex-only tests and rows are left out."""

import base64
from collections.abc import Mapping, Sequence
from copy import deepcopy
from itertools import chain
from pathlib import Path
from typing import Final, Literal, cast

import httpx
import pytest


from tests.ported.gemini import _shim as litellm
from tests.ported.gemini._shim import (
    convert_to_gemini_tool_call_result,
)
from tests.ported.gemini._shim import GoogleAIStudioGeminiConfig
from tests.ported.gemini._shim import (
    _extract_max_media_resolution_from_messages,
    _get_highest_media_resolution,
    gemini_convert_messages_with_history,
    transform_request_body,
)
from tests.ported.gemini._shim import AllMessageValues, ChatCompletionToolMessage
from tests.ported.gemini._shim import BlobType, ContentType, PartType
from tests.ported.gemini._shim import Message


@pytest.mark.parametrize("version", ["v1", "v1beta"])
@pytest.mark.parametrize(
    "metadata, expected",
    [
        ({}, {}),
        (
            {"document_metadata": {"start_page": 2, "end_page": 4, "content_layers": ["PAGE_TEXT"]}},
            {"document_metadata": {"startPage": 2, "endPage": 4, "contentLayers": ["PAGE_TEXT"]}},
        ),
        (
            {
                "spreadsheet_metadata": {
                    "sheet_index": 2,
                    "visible_cells": "A1:D10",
                    "content_layers": ["DATA", "VISUAL"],
                },
                "resolution": "high",
            },
            {
                "spreadsheet_metadata": {
                    "sheetIndex": 2,
                    "visibleCells": "A1:D10",
                    "contentLayers": ["DATA", "VISUAL"],
                },
                "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"},
            },
        ),
    ],
)
def test_file_inspection_preserves_slice_and_uri(
    version: str, metadata: dict[str, object], expected: dict[str, object]
) -> None:
    uri = f"https://generativelanguage.googleapis.com/{version}/files/report"
    messages = [
        {
            "role": "user",
            "content": [{"type": "file", "file": {"file_id": uri, "format": "application/pdf", **metadata}}],
        }
    ]
    original = deepcopy(messages)
    result = GoogleAIStudioGeminiConfig()._transform_messages(messages, model="gemini-3.8-flash")
    assert result == [
        {
            "role": "user",
            "parts": [{"file_data": {"file_uri": uri, "mime_type": "application/pdf"}, **expected}, {"text": " "}],
        }
    ]
    assert messages == original




@pytest.mark.parametrize(("part_resolution", "nested_media"), [(False, True), (True, False)])
def test_gemini_tool_file_media_uses_cost_map_flags(
    monkeypatch: pytest.MonkeyPatch, part_resolution: bool, nested_media: bool
) -> None:
    model: Final = "gemini-4-argon"
    monkeypatch.setitem(
        litellm.model_cost,
        f"gemini/{model}",
        {
            # literllm reads an entry only under its own provider.
            "litellm_provider": "gemini",
            "supports_part_media_resolution": part_resolution,
            "supports_media_in_tool_response": nested_media,
        },
    )
    uri: Final = "https://generativelanguage.googleapis.com/v1/files/report"
    messages: Final[list[AllMessageValues]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_report", "type": "function", "function": {"name": "get_report", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_report",
            "content": [{"type": "file", "file": {"file_id": uri, "format": "application/pdf", "resolution": "high"}}],
        },
    ]
    result: Final = GoogleAIStudioGeminiConfig()._transform_messages(messages, model=model)
    file_part: Final = {"file_data": {"file_uri": uri, "mime_type": "application/pdf"}}
    expected: Final = (
        [
            {
                "function_response": {
                    "id": "call_report",
                    "name": "get_report",
                    "response": {"content": ""},
                    "parts": [file_part],
                }
            }
        ]
        if nested_media
        else [
            {
                "function_response": {
                    "id": "call_report",
                    "name": "get_report",
                    "response": {"content": ""},
                }
            },
            {**file_part, "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"}},
        ]
    )
    assert result[-1]["parts"] == expected





@pytest.mark.parametrize("source", ["inline", "v1", "v1beta"])
@pytest.mark.parametrize(
    ("mime_type", "selection", "expected_selection"),
    [
        (
            "application/pdf",
            {"document_metadata": {"start_page": 3, "end_page": 4}},
            {"document_metadata": {"startPage": 3, "endPage": 4}},
        ),
        (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            {"spreadsheet_metadata": {"sheet_index": 2}},
            {"spreadsheet_metadata": {"sheetIndex": 2}},
        ),
    ],
)
def test_chat_tool_file_inspection_preserves_nested_selection(
    source: str, mime_type: str, selection: dict[str, object], expected_selection: dict[str, object]
) -> None:
    if source == "inline":
        file = {"file_data": f"data:{mime_type};base64,cGRm"}
        expected_part = {"inline_data": {"data": "cGRm", "mime_type": mime_type}}
    else:
        uri = f"https://generativelanguage.googleapis.com/{source}/files/report"
        file = {"file_id": uri}
        expected_part = {"file_data": {"file_uri": uri, "mime_type": mime_type}}
    messages: Final[list[AllMessageValues]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_media", "type": "function", "function": {"name": "get_media", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_media",
            "content": [
                {
                    "type": "file",
                    "file": {**file, **selection, "format": mime_type, "resolution": "low", "detail": "high"},
                }
            ],
        },
    ]
    result = GoogleAIStudioGeminiConfig()._transform_messages(messages, model="gemini-4-argon")
    assert result[-1]["parts"] == [
        {
            "function_response": {
                "id": "call_media",
                "name": "get_media",
                "response": {"content": ""},
                "parts": [
                    {**expected_part, **expected_selection, "media_resolution": {"level": "MEDIA_RESOLUTION_LOW"}}
                ],
            }
        }
    ]








@pytest.mark.parametrize("role", ["user", "assistant"])
def test_history_preserves_role_specific_priority_for_conflicting_file_sources(role: str) -> None:
    file: Final = {"file_id": "gs://media-test/sound.wav", "file_data": "data:audio/wav;base64,c291bmQ="}
    messages: Final = cast(list[AllMessageValues], [{"role": role, "content": [{"type": "file", "file": file}]}])
    part: Final = (
        {"file_data": {"file_uri": file["file_id"], "mime_type": "audio/wav"}}
        if role == "user"
        else {"inline_data": {"data": "c291bmQ=", "mime_type": "audio/wav"}}
    )
    assert gemini_convert_messages_with_history(messages) == [
        {"role": "user" if role == "user" else "model", "parts": [part, {"text": " "}] if role == "user" else [part]}
    ]








# Tests for issue #14556: Labels field provider-aware filtering
def test_google_genai_excludes_labels():
    """Test that Google GenAI/AI Studio endpoints exclude labels when custom_llm_provider='gemini'"""
    messages = [{"role": "user", "content": "test"}]
    optional_params = {"labels": {"project": "test", "team": "ai"}}
    litellm_params = {}

    result = transform_request_body(
        messages=messages,
        model="gemini-2.5-pro",
        optional_params=optional_params,
        custom_llm_provider="gemini",
        litellm_params=litellm_params,
        cached_content=None,
    )

    # Google GenAI/AI Studio should NOT include labels
    assert "labels" not in result
    assert "contents" in result














def test_empty_content_handling():
    """Test that empty content strings are properly handled in Gemini message transformation"""
    # Test with empty content in user message
    messages = [{"content": "", "role": "user"}]

    contents = gemini_convert_messages_with_history(messages=messages)

    assert contents == [{"role": "user", "parts": [{"text": " "}]}]


def test_transform_request_body_wraps_tool_result_with_json_schema_ref():
    """
    Regression: Gemini treats {"$ref": ...} objects inside functionResponse.response
    as references to named parts in function_response.parts and rejects the request.
    The shared request-body transformation must deliver schema-bearing tool output
    opaquely instead of structurally.
    Fixes: https://github.com/BerriAI/litellm/issues/38223
    """
    schema_json = (
        '{"$defs":{"humanScalar":{"type":"string"}},'
        '"type":"object","properties":{"value":{"$ref":"#/$defs/humanScalar"}}}'
    )
    messages = [
        {"role": "user", "content": "Inspect this schema."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_schema",
                    "type": "function",
                    "function": {"name": "inspect_schema", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_schema", "content": schema_json},
        {"role": "user", "content": "Acknowledge the result."},
    ]

    result = transform_request_body(
        messages=messages,
        model="gemini-2.0-flash",
        optional_params={},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )

    parts = [part for content in result["contents"] for part in content.get("parts", [])]
    function_responses = [
        part[key] for part in parts for key in ("function_response", "functionResponse") if key in part
    ]
    assert len(function_responses) == 1
    assert function_responses[0]["response"] == {"content": schema_json}


def test_thought_signature_extraction_from_response():
    """Test that thought signatures are extracted from Gemini response parts and stored in provider_specific_fields"""
    from tests.ported.gemini._shim import (
        VertexGeminiConfig,
    )
    from tests.ported.gemini._shim import HttpxPartType

    # Test case: Single function call with thought signature
    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    parts_with_signature = [
        HttpxPartType(
            functionCall={
                "name": "get_current_temperature",
                "args": {"location": "Paris"},
            },
            thoughtSignature=test_signature,
        )
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts_with_signature,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    # Verify thought signature is stored in provider_specific_fields
    assert tools is not None
    assert len(tools) == 1
    assert "provider_specific_fields" in tools[0]
    assert tools[0]["provider_specific_fields"]["thought_signature"] == test_signature


def test_thought_signature_parallel_function_calls():
    """Test that only the first function call in parallel calls has thought signature"""
    from tests.ported.gemini._shim import (
        VertexGeminiConfig,
    )
    from tests.ported.gemini._shim import HttpxPartType

    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Parallel function calls - only first has signature
    parts_parallel = [
        HttpxPartType(
            functionCall={
                "name": "get_current_temperature",
                "args": {"location": "Paris"},
            },
            thoughtSignature=test_signature,  # First FC has signature
        ),
        HttpxPartType(
            functionCall={
                "name": "get_current_temperature",
                "args": {"location": "London"},
            },
            # Second FC has no signature (parallel call)
        ),
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts_parallel,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    # Verify only first tool call has thought signature
    assert tools is not None
    assert len(tools) == 2
    assert "provider_specific_fields" in tools[0]
    assert tools[0]["provider_specific_fields"]["thought_signature"] == test_signature
    # Second tool call should not have thought signature
    assert "provider_specific_fields" not in tools[
        1
    ] or "thought_signature" not in tools[1].get("provider_specific_fields", {})


def test_thought_signature_preservation_in_conversion():
    """Test that thought signatures are preserved when converting assistant messages back to Gemini format"""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Assistant message with tool calls containing thought signatures
    assistant_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "Paris"}',
                },
                "index": 0,
                "provider_specific_fields": {
                    "thought_signature": test_signature,
                },
            },
            {
                "id": "call_def456",
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "London"}',
                },
                "index": 1,
                # No thought signature for parallel call
            },
        ],
    }

    gemini_parts = convert_to_gemini_tool_call_invoke(assistant_message)

    # Verify thought signature is preserved in first function call part
    assert len(gemini_parts) == 2
    assert "function_call" in gemini_parts[0]
    assert "thoughtSignature" in gemini_parts[0]
    assert gemini_parts[0]["thoughtSignature"] == test_signature

    # Verify second function call part does not have thought signature
    assert "function_call" in gemini_parts[1]
    assert "thoughtSignature" not in gemini_parts[1]


def test_thought_signature_sequential_function_calls():
    """Test that each sequential function call preserves its own thought signature"""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    signature_1 = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"
    signature_2 = "DifferentSignatureForSecondCall1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    # Sequential function calls - each has its own signature
    # This simulates a multi-step conversation where each step has a signature
    assistant_message_step1 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_step1",
                "type": "function",
                "function": {
                    "name": "check_flight",
                    "arguments": '{"flight": "AA100"}',
                },
                "index": 0,
                "provider_specific_fields": {
                    "thought_signature": signature_1,
                },
            },
        ],
    }

    assistant_message_step2 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_step2",
                "type": "function",
                "function": {
                    "name": "book_taxi",
                    "arguments": '{"destination": "airport"}',
                },
                "index": 0,
                "provider_specific_fields": {
                    "thought_signature": signature_2,
                },
            },
        ],
    }

    gemini_parts_step1 = convert_to_gemini_tool_call_invoke(assistant_message_step1)
    gemini_parts_step2 = convert_to_gemini_tool_call_invoke(assistant_message_step2)

    # Verify each step preserves its own signature
    assert len(gemini_parts_step1) == 1
    assert gemini_parts_step1[0]["thoughtSignature"] == signature_1

    assert len(gemini_parts_step2) == 1
    assert gemini_parts_step2[0]["thoughtSignature"] == signature_2


def test_thought_signature_with_function_call_mode():
    """Test thought signature extraction in function_call mode (is_function_call=True)"""
    from tests.ported.gemini._shim import (
        VertexGeminiConfig,
    )
    from tests.ported.gemini._shim import HttpxPartType

    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    parts_with_signature = [
        HttpxPartType(
            functionCall={
                "name": "get_current_weather",
                "args": {"location": "Tokyo"},
            },
            thoughtSignature=test_signature,
        )
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts_with_signature,
        cumulative_tool_call_idx=0,
        is_function_call=True,
    )

    # Verify thought signature is stored in function's provider_specific_fields
    assert function is not None
    # Function should be dict-like (TypedDict or dict)
    assert hasattr(function, "__getitem__") or isinstance(function, dict)
    assert "provider_specific_fields" in function
    assert function["provider_specific_fields"]["thought_signature"] == test_signature
    assert tools is None


def test_dummy_signature_added_for_gemini_3_conversation_history():
    """Test that dummy signatures are added when transferring conversation history from older models (like gemini-2.5-flash) to gemini-3."""
    import base64

    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    # Simulate conversation history from gemini-2.5-flash (no thought signature)
    assistant_message_from_older_model = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "Paris"}',
                },
                "index": 0,
                # No provider_specific_fields - older model doesn't provide signatures
            },
        ],
    }

    # Convert to Gemini format for gemini-3-pro-preview (should add dummy signature)
    gemini_parts = convert_to_gemini_tool_call_invoke(
        assistant_message_from_older_model, model="gemini-3-pro-preview"
    )

    # Verify dummy signature is added
    assert len(gemini_parts) == 1
    assert "function_call" in gemini_parts[0]
    assert "thoughtSignature" in gemini_parts[0]

    # Verify it's the expected dummy signature (base64 encoded "skip_thought_signature_validator")
    expected_dummy = base64.b64encode(b"skip_thought_signature_validator").decode(
        "utf-8"
    )
    assert gemini_parts[0]["thoughtSignature"] == expected_dummy


def test_dummy_signature_not_added_for_gemini_2_5():
    """Test that dummy signatures are NOT added when target model is not gemini-3."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    # Simulate conversation history from gemini-2.5-flash (no thought signature)
    assistant_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "Paris"}',
                },
                "index": 0,
                # No provider_specific_fields
            },
        ],
    }

    # Convert to Gemini format for gemini-2.5-flash (should NOT add dummy signature)
    gemini_parts = convert_to_gemini_tool_call_invoke(
        assistant_message, model="gemini-2.5-flash"
    )

    # Verify no dummy signature is added for non-gemini-3 models
    assert len(gemini_parts) == 1
    assert "function_call" in gemini_parts[0]
    assert "thoughtSignature" not in gemini_parts[0]


def test_dummy_signature_not_added_when_signature_exists():
    """Test that dummy signatures are NOT added when a real signature already exists."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    real_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Assistant message with existing thought signature
    assistant_message_with_signature = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "Paris"}',
                    "provider_specific_fields": {
                        "thought_signature": real_signature,
                    },
                },
                "index": 0,
            },
        ],
    }

    # Convert to Gemini format for gemini-3-pro-preview
    gemini_parts = convert_to_gemini_tool_call_invoke(
        assistant_message_with_signature, model="gemini-3-pro-preview"
    )

    # Verify real signature is preserved, not replaced with dummy
    assert len(gemini_parts) == 1
    assert "function_call" in gemini_parts[0]
    assert "thoughtSignature" in gemini_parts[0]
    assert gemini_parts[0]["thoughtSignature"] == real_signature


def test_dummy_signature_with_function_call_mode():
    """Test that dummy signatures are added for function_call mode when converting to gemini-3."""
    import base64

    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    # Assistant message with function_call (not tool_calls) and no signature
    assistant_message_function_call = {
        "role": "assistant",
        "content": None,
        "function_call": {
            "name": "get_current_temperature",
            "arguments": '{"location": "Paris"}',
            # No provider_specific_fields
        },
    }

    # Convert to Gemini format for gemini-3-pro-preview
    gemini_parts = convert_to_gemini_tool_call_invoke(
        assistant_message_function_call, model="gemini-3-pro-preview"
    )

    # Verify dummy signature is added
    assert len(gemini_parts) == 1
    assert "function_call" in gemini_parts[0]
    assert "thoughtSignature" in gemini_parts[0]

    # Verify it's the expected dummy signature
    expected_dummy = base64.b64encode(b"skip_thought_signature_validator").decode(
        "utf-8"
    )
    assert gemini_parts[0]["thoughtSignature"] == expected_dummy


def _parallel_tool_calls(*signatures):
    return [
        {
            "id": f"call_{idx}",
            "type": "function",
            "function": {
                "name": f"tool_{idx}",
                "arguments": '{"location": "Paris"}',
                **(
                    {"provider_specific_fields": {"thought_signature": signature}}
                    if signature is not None
                    else {}
                ),
            },
            "index": idx,
        }
        for idx, signature in enumerate(signatures)
    ]


def _parallel_tool_calls_signed_via_id(*signatures):
    """Parallel tool calls in the shape LiteLLM actually hands back to clients.

    The signature rides in the tool call id behind __thought__, which is what an
    OpenAI-format client echoes back on the next turn.
    """
    from tests.ported.gemini._shim import (
        encode_tool_call_id_with_signature,
    )

    return [
        {
            "id": encode_tool_call_id_with_signature(f"call_{idx}", signature),
            "type": "function",
            "function": {"name": f"tool_{idx}", "arguments": '{"location": "Paris"}'},
            "index": idx,
        }
        for idx, signature in enumerate(signatures)
    ]


REAL_THOUGHT_SIGNATURE = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n"
PLACEHOLDER_SIGNATURE = base64.b64encode(b"skip_thought_signature_validator").decode(
    "utf-8"
)


def test_dummy_signature_only_on_first_parallel_tool_call():
    """Google documents the placeholder as a last resort that degrades quality, so an unsigned
    parallel turn replayed to gemini-3 gets a budget of exactly one."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(None, None, None),
        },
        model="gemini-3-pro-preview",
    )

    assert len(gemini_parts) == 3
    assert gemini_parts[0]["thoughtSignature"] == PLACEHOLDER_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]
    assert "thoughtSignature" not in gemini_parts[2]


def test_real_signature_on_first_parallel_tool_call_leaves_siblings_empty():
    """Gemini signs only the first of N parallel function calls, so a faithful replay has
    nothing to attach to the siblings."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(REAL_THOUGHT_SIGNATURE, None, None),
        },
        model="gemini-3-pro-preview",
    )

    assert len(gemini_parts) == 3
    assert gemini_parts[0]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]
    assert "thoughtSignature" not in gemini_parts[2]


def test_real_signature_on_later_parallel_tool_call_is_preserved():
    """Clients may reorder or drop calls, so a signature that lands on a non-first call is
    still the model's own and must survive the round trip."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(None, REAL_THOUGHT_SIGNATURE),
        },
        model="gemini-3-pro-preview",
    )

    assert len(gemini_parts) == 2
    assert gemini_parts[0]["thoughtSignature"] == PLACEHOLDER_SIGNATURE
    assert gemini_parts[1]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE


def test_no_signatures_on_parallel_tool_calls_for_gemini_2_5():
    """Non-gemini-3 models never get a placeholder signature, on any call."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(None, None),
        },
        model="gemini-2.5-flash",
    )

    assert len(gemini_parts) == 2
    assert all("thoughtSignature" not in part for part in gemini_parts)


def test_signature_embedded_in_tool_call_id_only_on_first_parallel_call():
    """The production shape: the signature arrives inside the first call's id, siblings have bare ids."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls_signed_via_id(
                REAL_THOUGHT_SIGNATURE, None, None
            ),
        },
        model="gemini-3-pro-preview",
    )

    assert len(gemini_parts) == 3
    assert gemini_parts[0]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]
    assert "thoughtSignature" not in gemini_parts[2]


def test_tool_level_provider_specific_fields_signature_leaves_siblings_empty():
    """A signature on the tool call itself, rather than on its function, behaves the same way."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    tool_calls = _parallel_tool_calls(None, None)
    tool_calls[0]["provider_specific_fields"] = {
        "thought_signature": REAL_THOUGHT_SIGNATURE
    }

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        model="gemini-3-pro-preview",
    )

    assert len(gemini_parts) == 2
    assert gemini_parts[0]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]


def test_placeholder_lands_on_first_emitted_part_not_first_tool_call_entry():
    """A non-function entry (e.g. an OpenAI custom tool call) emits no part, so it must not
    consume the one placeholder slot and leave the real first function call bare."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    tool_calls = [
        {"id": "call_custom", "type": "custom", "custom": {"name": "noop", "input": ""}}
    ] + _parallel_tool_calls(None, None)

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        model="gemini-3-pro-preview",
    )

    assert len(gemini_parts) == 2
    assert gemini_parts[0]["thoughtSignature"] == PLACEHOLDER_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]


def test_no_placeholder_when_model_is_unknown():
    """Without a model there is nothing to prove the target needs a placeholder, so none is added."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(None, None),
        },
    )

    assert len(gemini_parts) == 2
    assert all("thoughtSignature" not in part for part in gemini_parts)


def test_real_signature_forwarded_to_gemini_2_5_without_placeholder_siblings():
    """Older models still receive a real signature that a client replays, and still get no placeholder."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(REAL_THOUGHT_SIGNATURE, None),
        },
        model="gemini-2.5-flash",
    )

    assert len(gemini_parts) == 2
    assert gemini_parts[0]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]


def test_parallel_tool_call_history_replayed_through_full_message_conversion():
    """End to end through the message-history converter, the path a real /chat/completions replay takes."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {"role": "user", "content": "Weather in Paris, London and Tokyo?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls_signed_via_id(REAL_THOUGHT_SIGNATURE, None, None),
        },
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    model_parts = contents[1]["parts"]
    assert len(model_parts) == 3
    assert model_parts[0]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in model_parts[1]
    assert "thoughtSignature" not in model_parts[2]


@pytest.mark.parametrize(
    "model",
    ["gemini-3.5-flash", "vertex_ai/gemini-3.5-flash", "gemini/gemini-3.5-flash"],
)
def test_natively_signed_parallel_turn_never_carries_a_placeholder(model):
    """A native gemini-3.5 parallel turn replays with zero skip_thought_signature_validator parts.

    Fabricating the placeholder alongside a real signature is what produced empty text responses
    on gemini-3.5 parallel function calling, so the whole payload has to stay placeholder-free.
    """
    import json

    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {"role": "user", "content": "Weather in Paris, London and Tokyo?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls_signed_via_id(REAL_THOUGHT_SIGNATURE, None, None),
        },
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model=model)

    model_parts = contents[1]["parts"]
    assert len(model_parts) == 3
    assert model_parts[0]["thoughtSignature"] == REAL_THOUGHT_SIGNATURE
    assert "thoughtSignature" not in model_parts[1]
    assert "thoughtSignature" not in model_parts[2]
    assert PLACEHOLDER_SIGNATURE not in json.dumps(contents)


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "vertex_ai/gemini-3.5-flash",
        "vertex_ai/gemini-3.7-flash",
        "vertex_ai/gemini-3.8-flash",
        "gemini/gemini-3.5-flash",
        "gemini/gemini-3.7-flash",
        "gemini/gemini-3.8-flash",
    ],
)
def test_placeholder_scoped_to_first_call_across_gemini_3_variants(model):
    """The gemini-3 gate is a substring match, so every family member and prefix form has to
    land on the same one-placeholder budget rather than only the versions we happened to try."""
    from tests.ported.gemini._shim import (
        convert_to_gemini_tool_call_invoke,
    )

    gemini_parts = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _parallel_tool_calls(None, None, None),
        },
        model=model,
    )

    assert len(gemini_parts) == 3
    assert gemini_parts[0]["thoughtSignature"] == PLACEHOLDER_SIGNATURE
    assert "thoughtSignature" not in gemini_parts[1]
    assert "thoughtSignature" not in gemini_parts[2]


def test_signed_text_part_survives_alongside_unsigned_parallel_tool_calls():
    """Text-part and function-call signatures are collected by separate code paths, so scoping the
    placeholder must not disturb a real signature that arrived on the text part."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    msg = {
        "role": "assistant",
        "content": "Checking all three cities.",
        "provider_specific_fields": {"thought_signatures": ["real_25_signature"]},
        "tool_calls": _parallel_tool_calls(None, None, None),
    }

    parts = gemini_convert_messages_with_history(messages=[msg], model="gemini-3-pro-preview")[0]["parts"]

    assert parts[0]["text"] == "Checking all three cities."
    assert parts[0]["thoughtSignature"] == "real_25_signature"
    assert parts[1]["thoughtSignature"] == PLACEHOLDER_SIGNATURE
    assert "thoughtSignature" not in parts[2]
    assert "thoughtSignature" not in parts[3]


# Tests for media_resolution (detail parameter) handling - Issue #17084
class TestMediaResolution:
    """Tests for media_resolution handling in Gemini 2.x models"""

    def test_get_highest_media_resolution_high_wins(self):
        """Test that 'high' resolution takes precedence over 'low'"""
        assert _get_highest_media_resolution("low", "high") == "high"
        assert _get_highest_media_resolution("high", "low") == "high"
        assert _get_highest_media_resolution(None, "high") == "high"
        assert _get_highest_media_resolution("high", None) == "high"

    def test_get_highest_media_resolution_low_over_none(self):
        """Test that 'low' resolution takes precedence over None"""
        assert _get_highest_media_resolution(None, "low") == "low"
        assert _get_highest_media_resolution("low", None) == "low"

    def test_get_highest_media_resolution_same_values(self):
        """Test handling of same resolution values"""
        assert _get_highest_media_resolution("high", "high") == "high"
        assert _get_highest_media_resolution("low", "low") == "low"
        assert _get_highest_media_resolution(None, None) is None

    def test_get_highest_media_resolution_medium(self):
        """Test that 'medium' resolution is correctly ranked between 'low' and 'high'"""
        assert _get_highest_media_resolution("low", "medium") == "medium"
        assert _get_highest_media_resolution("medium", "low") == "medium"
        assert _get_highest_media_resolution("medium", "high") == "high"
        assert _get_highest_media_resolution("high", "medium") == "high"
        assert _get_highest_media_resolution(None, "medium") == "medium"
        assert _get_highest_media_resolution("medium", None) == "medium"

    def test_get_highest_media_resolution_ultra_high(self):
        """Test that 'ultra_high' resolution takes precedence over all others"""
        assert _get_highest_media_resolution("high", "ultra_high") == "ultra_high"
        assert _get_highest_media_resolution("ultra_high", "high") == "ultra_high"
        assert _get_highest_media_resolution("medium", "ultra_high") == "ultra_high"
        assert _get_highest_media_resolution("low", "ultra_high") == "ultra_high"
        assert _get_highest_media_resolution(None, "ultra_high") == "ultra_high"
        assert _get_highest_media_resolution("ultra_high", None) == "ultra_high"

    def test_extract_max_media_resolution_single_image_high(self):
        """Test extraction of media resolution from single image with detail=high"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,abc123",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]
        assert _extract_max_media_resolution_from_messages(messages) == "high"

    def test_extract_max_media_resolution_single_image_low(self):
        """Test extraction of media resolution from single image with detail=low"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,abc123",
                            "detail": "low",
                        },
                    },
                ],
            }
        ]
        assert _extract_max_media_resolution_from_messages(messages) == "low"

    def test_extract_max_media_resolution_no_detail(self):
        """Test extraction when no detail parameter is provided"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc123"},
                    },
                ],
            }
        ]
        assert _extract_max_media_resolution_from_messages(messages) is None

    def test_extract_max_media_resolution_multiple_images_mixed(self):
        """Test that highest resolution is returned when multiple images have different details"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these images"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,abc123",
                            "detail": "low",
                        },
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,def456",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]
        assert _extract_max_media_resolution_from_messages(messages) == "high"

    def test_extract_max_media_resolution_text_only(self):
        """Test extraction from messages with no images"""
        messages = [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well!"},
        ]
        assert _extract_max_media_resolution_from_messages(messages) is None

    @pytest.mark.parametrize("part", [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"}},
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"},
        {"type": "input_file", "file_data": "data:application/pdf;base64,cGRm", "detail": "high"},
    ])
    def test_transform_request_body_gemini_2x_adds_media_resolution(self, part):
        """Test that media_resolution is added to generationConfig for Gemini 2.x models"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    part,
                ],
            }
        ]

        result = transform_request_body(
            messages=messages,
            model="gemini-2.5-flash",
            optional_params={},
            custom_llm_provider="gemini",
            litellm_params={},
            cached_content=None,
        )

        assert "generationConfig" in result
        assert "mediaResolution" in result["generationConfig"]
        assert result["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"

    def test_transform_request_body_gemini_2x_low_resolution(self):
        """Test that low media_resolution is correctly added for Gemini 2.x"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgo=",
                            "detail": "low",
                        },
                    },
                ],
            }
        ]

        result = transform_request_body(
            messages=messages,
            model="gemini-2.5-flash",
            optional_params={},
            custom_llm_provider="gemini",
            litellm_params={},
            cached_content=None,
        )

        assert "generationConfig" in result
        assert "mediaResolution" in result["generationConfig"]
        assert result["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_LOW"

    def test_transform_request_body_gemini_3_no_global_media_resolution(self):
        """Test that Gemini 3 models don't add media_resolution to generationConfig (they use per-part)"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgo=",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]

        result = transform_request_body(
            messages=messages,
            model="gemini-3-pro-preview",
            optional_params={},
            custom_llm_provider="gemini",
            litellm_params={},
            cached_content=None,
        )

        # Gemini 3 should NOT have mediaResolution in generationConfig
        # (it's handled per-part in the content transformation)
        if "generationConfig" in result:
            assert "mediaResolution" not in result["generationConfig"]

    def test_transform_request_body_no_detail_no_media_resolution(self):
        """Test that no mediaResolution is added when detail is not specified"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                    },
                ],
            }
        ]

        result = transform_request_body(
            messages=messages,
            model="gemini-2.5-flash",
            optional_params={},
            custom_llm_provider="gemini",
            litellm_params={},
            cached_content=None,
        )

        # When no detail is specified, mediaResolution should not be in generationConfig
        if "generationConfig" in result:
            assert "mediaResolution" not in result["generationConfig"]

    def test_extract_max_media_resolution_file_type_with_detail(self):
        """Test that detail is extracted from file content type, not just image_url"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this file?"},
                    {
                        "type": "file",
                        "file": {
                            "file_data": "data:image/png;base64,abc123",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]
        assert _extract_max_media_resolution_from_messages(messages) == "high"

    def test_extract_max_media_resolution_mixed_image_and_file(self):
        """Test that highest detail is returned across both image_url and file types"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,abc123",
                            "detail": "low",
                        },
                    },
                    {
                        "type": "file",
                        "file": {
                            "file_data": "data:image/png;base64,def456",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]
        assert _extract_max_media_resolution_from_messages(messages) == "high"

    def test_transform_request_body_gemini_1x_no_media_resolution(self):
        """Test that Gemini 1.x models don't get mediaResolution in generationConfig"""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgo=",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]

        result = transform_request_body(
            messages=messages,
            model="gemini-1.5-pro",
            optional_params={},
            custom_llm_provider="gemini",
            litellm_params={},
            cached_content=None,
        )

        # Gemini 1.x should NOT have mediaResolution (not supported)
        if "generationConfig" in result:
            assert "mediaResolution" not in result["generationConfig"]


# Tests for VideoMetadata support across all Gemini models (Issue #25474)
class TestVideoMetadataAllGeminiModels:
    """Tests that video_metadata (fps, start_offset, end_offset) works for all Gemini models"""

    def _make_video_messages(self, video_metadata: dict) -> list:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this video"},
                    {
                        "type": "file",
                        "file": {
                            "file_id": "gs://bucket/video.mp4",
                            "format": "video/mp4",
                            "video_metadata": video_metadata,
                        },
                    },
                ],
            }
        ]

    def _get_file_part(self, contents: list) -> dict:
        for part in contents[0]["parts"]:
            if "file_data" in part:
                return part
        raise AssertionError("No file part found in contents")

    def test_video_metadata_fps_gemini_2_5_flash(self):
        """Gemini 2.5 Flash: fps in video_metadata should be forwarded (Issue #25474)"""
        messages = self._make_video_messages({"fps": 5})
        contents = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")
        file_part = self._get_file_part(contents)
        assert "video_metadata" in file_part
        assert file_part["video_metadata"]["fps"] == 5

    def test_video_metadata_fps_gemini_2_5_pro(self):
        """Gemini 2.5 Pro: fps in video_metadata should be forwarded (Issue #25474)"""
        messages = self._make_video_messages({"fps": 10})
        contents = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-pro")
        file_part = self._get_file_part(contents)
        assert "video_metadata" in file_part
        assert file_part["video_metadata"]["fps"] == 10

    def test_video_metadata_offsets_gemini_2_5_flash(self):
        """Gemini 2.5 Flash: start_offset/end_offset converted to camelCase (Issue #25474)"""
        messages = self._make_video_messages({"start_offset": "5s", "end_offset": "30s"})
        contents = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")
        file_part = self._get_file_part(contents)
        assert "video_metadata" in file_part
        vm = file_part["video_metadata"]
        assert vm["startOffset"] == "5s"
        assert vm["endOffset"] == "30s"

    def test_video_metadata_all_fields_gemini_2_5_flash(self):
        """Gemini 2.5 Flash: all video_metadata fields forwarded correctly (Issue #25474)"""
        messages = self._make_video_messages({"fps": 5, "start_offset": "10s", "end_offset": "60s"})
        contents = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")
        file_part = self._get_file_part(contents)
        assert "video_metadata" in file_part
        vm = file_part["video_metadata"]
        assert vm["fps"] == 5
        assert vm["startOffset"] == "10s"
        assert vm["endOffset"] == "60s"

    def test_video_metadata_gemini_1_5_pro(self):
        """Gemini 1.5 Pro: video_metadata should also be forwarded (Issue #25474)"""
        messages = self._make_video_messages({"fps": 2})
        contents = gemini_convert_messages_with_history(messages=messages, model="gemini-1.5-pro")
        file_part = self._get_file_part(contents)
        assert "video_metadata" in file_part
        assert file_part["video_metadata"]["fps"] == 2


def test_convert_tool_response_with_base64_image():
    """Test tool response with base64 data URI image."""
    # Create a small test image (1x1 red pixel PNG)
    test_image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    image_data_uri = f"data:image/png;base64,{test_image_base64}"

    # Create tool message with image
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_test123",
        "content": [
            {
                "type": "text",
                "text": '{"url": "https://example.com", "status": "success"}',
            },
            {"type": "input_image", "image_url": image_data_uri},
        ],
    }

    # Mock last message with tool calls
    last_message_with_tool_calls = {
        "tool_calls": [
            {
                "id": "call_test123",
                "function": {"name": "click_at", "arguments": '{"x": 100, "y": 200}'},
            }
        ]
    }

    # Convert tool response with nested multimodal functionResponse.parts.
    result = convert_to_gemini_tool_call_result(
        tool_message, last_message_with_tool_calls
    )

    assert isinstance(result, list), "Should return a parts list when media is present"
    assert len(result) == 1, "Should return one function_response part"
    result_part = result[0]
    assert "function_response" in result_part
    assert "inline_data" not in result_part
    function_response = result_part["function_response"]
    assert function_response["name"] == "click_at"
    assert "response" in function_response
    # Verify JSON response is parsed correctly
    assert "url" in function_response["response"]
    assert function_response["response"]["url"] == "https://example.com"

    # Check inline_data is nested under functionResponse.parts.
    assert "parts" in function_response
    assert len(function_response["parts"]) == 1
    inline_data: BlobType = function_response["parts"][0]["inline_data"]
    assert "data" in inline_data
    assert "mime_type" in inline_data
    assert inline_data["mime_type"] == "image/png"
    assert inline_data["data"] == test_image_base64


@pytest.mark.parametrize("provider", ["gemini", "vertex_ai", "vertex_ai_beta"])
@pytest.mark.parametrize(
    "model,nested",
    [
        (None, True),
        ("gemini-2.5-pro", False),
        ("gemini/gemini-2.5-flash", False),
        ("vertex_ai/gemini-2.5-flash-lite", False),
        ("123456789", False),
        ("gemini-3.8-flash", True),
        ("gemini/gemini-3.8-flash", True),
        ("vertex_ai/gemini-3.8-flash", True),
        ("gemini-flash-latest", True),
    ],
)
def test_gemini_history_places_tool_media_for_model(
    model: str | None,
    nested: bool,
    provider: Literal["gemini", "vertex_ai", "vertex_ai_beta"],
) -> None:
    test_image_base64: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    messages: Final = [
        {"role": "user", "content": "Get me an image"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_get_image",
                    "type": "function",
                    "function": {"name": "get_image", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_get_image",
            "content": [
                {"type": "text", "text": '{"image_ref": "inline"}'},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": test_image_base64,
                    },
                },
                {
                    "type": "file",
                    "file": {"file_data": "data:application/pdf;base64,JVBERi0xLjQ="},
                },
            ],
        },
        {"role": "user", "content": "Describe the image and file again"},
    ]

    contents: Final = (
        gemini_convert_messages_with_history(messages=messages)
        if model is None
        else transform_request_body(
            messages=messages,
            model=model,
            custom_llm_provider=provider,
            optional_params={},
            litellm_params={},
            cached_content=None,
        )["contents"]
    )
    media_parts: Final = [
        {
            "inline_data": {
                "data": test_image_base64,
                "mime_type": "image/png",
            }
        },
        {"inline_data": {"data": "JVBERi0xLjQ=", "mime_type": "application/pdf"}},
    ]
    function_response: Final = {
        "name": "get_image",
        "response": {"image_ref": "inline"},
        **({"id": "call_get_image"} if model is not None and nested else {}),
        **({"parts": media_parts} if nested else {}),
    }
    assert contents[-2] == {
        "role": "user",
        "parts": [
            {"function_response": function_response},
            *([] if nested else media_parts),
        ],
    }
    assert contents[-1] == {
        "role": "user",
        "parts": [{"text": "Describe the image and file again"}],
    }


def test_convert_tool_response_text_only():
    """Test tool response with only text (no image)."""
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_test789",
        "content": [
            {"type": "text", "text": '{"status": "completed", "result": "success"}'}
        ],
    }

    last_message_with_tool_calls = {
        "tool_calls": [
            {
                "id": "call_test789",
                "function": {"name": "wait_5_seconds", "arguments": "{}"},
            }
        ]
    }

    result = convert_to_gemini_tool_call_result(
        tool_message, last_message_with_tool_calls
    )

    # Should be a single part (no list) when no image
    assert not isinstance(result, list), "Should return single part when no image"

    # Check function_response exists
    assert "function_response" in result
    function_response = result["function_response"]
    assert function_response["name"] == "wait_5_seconds"
    # Verify JSON response is parsed correctly
    assert "status" in function_response["response"]
    assert function_response["response"]["status"] == "completed"

    # Check inline_data does NOT exist (no image provided)
    assert "inline_data" not in result


def test_file_data_field_order():
    """
    Test that file_data fields are in the correct order (mime_type before file_uri).

    The Gemini API is sensitive to field order in the file_data object.
    This test verifies that mime_type comes before file_uri in both:
    1. Dictionary key order
    2. JSON serialization

    Related issue: Gemini API returns 400 INVALID_ARGUMENT when fields are in wrong order.
    """
    import json

    from tests.ported.gemini._shim import _process_gemini_media

    # Test with HTTPS URL and explicit format (audio file)
    file_url = "https://generativelanguage.googleapis.com/v1beta/files/test123"
    format = "audio/mpeg"

    result = _process_gemini_media(image_url=file_url, format=format)

    # Verify the result has file_data
    assert "file_data" in result
    file_data = result["file_data"]

    # Verify both fields are present
    assert "mime_type" in file_data
    assert "file_uri" in file_data
    assert file_data["mime_type"] == "audio/mpeg"
    assert file_data["file_uri"] == file_url

    # Verify field order by checking dictionary keys
    # In Python 3.7+, dict maintains insertion order
    file_data_keys = list(file_data.keys())
    assert file_data_keys.index("mime_type") < file_data_keys.index(
        "file_uri"
    ), "mime_type must come before file_uri in the file_data dict"

    # Also verify by serializing to JSON string
    json_str = json.dumps(file_data)
    mime_type_pos = json_str.find('"mime_type"')
    file_uri_pos = json_str.find('"file_uri"')
    assert (
        mime_type_pos < file_uri_pos
    ), "mime_type must appear before file_uri in JSON serialization"


def test_file_data_field_order_gcs_urls():
    """Test that GCS URLs also maintain correct field order."""

    from tests.ported.gemini._shim import _process_gemini_media

    # Test with GCS URL
    gcs_url = "gs://bucket/audio.mp3"

    result = _process_gemini_media(image_url=gcs_url)

    # Verify the result has file_data
    assert "file_data" in result
    file_data = result["file_data"]

    # Verify both fields are present
    assert "mime_type" in file_data
    assert "file_uri" in file_data

    # Verify field order
    file_data_keys = list(file_data.keys())
    assert file_data_keys.index("mime_type") < file_data_keys.index(
        "file_uri"
    ), "mime_type must come before file_uri in the file_data dict"


def test_gemini_files_api_uri_without_format():
    """
    Test that Gemini Files API URIs work WITHOUT an explicit format/mime_type.

    When a user uploads a file via the Gemini Files API and then references it
    by URI (https://generativelanguage.googleapis.com/v1beta/files/...),
    the file is already on Google's servers. These URLs return 403 when
    fetched directly, so _process_gemini_media must NOT try to resolve the
    MIME type via HTTP.  Instead it should pass the URI through as file_data
    and let the Gemini API resolve the type from its stored metadata.

    Related issue: https://github.com/BerriAI/litellm/issues/24907
    """
    from tests.ported.gemini._shim import _process_gemini_media

    file_url = "https://generativelanguage.googleapis.com/v1beta/files/37eh7rsw1vfe"

    # Should NOT raise — previously this hit the generic https:// handler
    # which called _get_image_mime_type_from_url() and got a 403.
    result = _process_gemini_media(image_url=file_url)

    assert "file_data" in result
    file_data = result["file_data"]
    assert file_data["file_uri"] == file_url
    # When no format is provided, mime_type should be absent so the
    # Gemini API infers it from the stored file metadata.
    assert "mime_type" not in file_data


def test_gemini_files_api_uri_with_format():
    """
    Test that Gemini Files API URIs correctly forward an explicit format.

    Related issue: https://github.com/BerriAI/litellm/issues/24907
    """
    from tests.ported.gemini._shim import _process_gemini_media

    file_url = "https://generativelanguage.googleapis.com/v1beta/files/n1vhxa28lyaw"

    result = _process_gemini_media(image_url=file_url, format="text/plain")

    assert "file_data" in result
    file_data = result["file_data"]
    assert file_data["file_uri"] == file_url
    assert file_data["mime_type"] == "text/plain"










def test_convert_tool_response_with_pdf_file():
    """Test tool response with PDF file content using file_data field."""
    # Create a minimal test PDF (base64 encoded)
    test_pdf_base64 = "JVBERi0xLjQKJeLjz9MKMSAwIG9iago8PC9UeXBlL0NhdGFsb2cvUGFnZXMgMiAwIFI+PgplbmRvYmoKdHJhaWxlcgo8PC9TaXplIDQvUm9vdCAxIDAgUj4+CnN0YXJ0eHJlZgoyMTYKJSVFT0Y="
    file_data_uri = f"data:application/pdf;base64,{test_pdf_base64}"

    # Create tool message with file
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_pdf_test",
        "content": [
            {"type": "text", "text": '{"status": "success", "pages": 1}'},
            {"type": "file", "file_data": file_data_uri},
        ],
    }

    # Mock last message with tool calls
    last_message_with_tool_calls = {
        "tool_calls": [
            {
                "id": "call_pdf_test",
                "function": {
                    "name": "analyze_document",
                    "arguments": '{"path": "/tmp/doc.pdf"}',
                },
            }
        ]
    }

    # Convert tool response with nested multimodal functionResponse.parts.
    result = convert_to_gemini_tool_call_result(
        tool_message, last_message_with_tool_calls
    )

    assert isinstance(result, list), "Should return a parts list when media is present"
    assert len(result) == 1, "Should return one function_response part"
    result_part = result[0]
    assert "function_response" in result_part
    assert "inline_data" not in result_part
    function_response = result_part["function_response"]
    assert function_response["name"] == "analyze_document"
    assert "response" in function_response
    # Verify JSON response is parsed correctly
    assert "status" in function_response["response"]
    assert function_response["response"]["status"] == "success"

    # Check inline_data is nested under functionResponse.parts.
    assert "parts" in function_response
    assert len(function_response["parts"]) == 1
    inline_data: BlobType = function_response["parts"][0]["inline_data"]
    assert "data" in inline_data
    assert "mime_type" in inline_data
    assert inline_data["mime_type"] == "application/pdf"
    assert inline_data["data"] == test_pdf_base64


def test_convert_tool_response_with_input_file_type():
    """Test tool response with input_file content type (Responses API format)."""
    # Create a minimal test PDF (base64 encoded)
    test_pdf_base64 = "JVBERi0xLjQKJeLjz9MKMSAwIG9iago8PC9UeXBlL0NhdGFsb2cvUGFnZXMgMiAwIFI+PgplbmRvYmoKdHJhaWxlcgo8PC9TaXplIDQvUm9vdCAxIDAgUj4+CnN0YXJ0eHJlZgoyMTYKJSVFT0Y="
    file_data_uri = f"data:application/pdf;base64,{test_pdf_base64}"

    # Create tool message with input_file type
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_input_file_test",
        "content": [{"type": "input_file", "file_data": file_data_uri}],
    }

    # Mock last message with tool calls
    last_message_with_tool_calls = {
        "tool_calls": [
            {
                "id": "call_input_file_test",
                "function": {"name": "read_file", "arguments": "{}"},
            }
        ]
    }

    # Convert tool response
    result = convert_to_gemini_tool_call_result(
        tool_message, last_message_with_tool_calls
    )

    # Check inline_data is nested under functionResponse.parts.
    assert isinstance(result, list), "Should return a parts list when media is present"
    assert len(result) == 1, "Should return one function_response part"
    function_response = result[0]["function_response"]
    assert (
        function_response["parts"][0]["inline_data"]["mime_type"] == "application/pdf"
    )


def test_convert_tool_response_with_nested_file_object():
    """Test tool response with file content using nested file object format."""
    # Create a minimal test PDF (base64 encoded)
    test_pdf_base64 = "JVBERi0xLjQKJeLjz9MKMSAwIG9iago8PC9UeXBlL0NhdGFsb2cvUGFnZXMgMiAwIFI+PgplbmRvYmoKdHJhaWxlcgo8PC9TaXplIDQvUm9vdCAxIDAgUj4+CnN0YXJ0eHJlZgoyMTYKJSVFT0Y="
    file_data_uri = f"data:application/pdf;base64,{test_pdf_base64}"

    # Create tool message with nested file object (OpenAI Agents SDK format)
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_nested_test",
        "content": [{"type": "file", "file": {"file_data": file_data_uri}}],
    }

    # Mock last message with tool calls
    last_message_with_tool_calls = {
        "tool_calls": [
            {
                "id": "call_nested_test",
                "function": {"name": "process_document", "arguments": "{}"},
            }
        ]
    }

    # Convert tool response
    result = convert_to_gemini_tool_call_result(
        tool_message, last_message_with_tool_calls
    )

    # Check inline_data is nested under functionResponse.parts.
    assert isinstance(result, list), "Should return a parts list when media is present"
    assert len(result) == 1, "Should return one function_response part"
    function_response = result[0]["function_response"]
    inline_data: BlobType = function_response["parts"][0]["inline_data"]
    assert "data" in inline_data
    assert "mime_type" in inline_data
    assert inline_data["mime_type"] == "application/pdf"
    assert inline_data["data"] == test_pdf_base64


def test_assistant_message_with_images_field():
    """
    Test that assistant messages with images field are properly converted to Gemini format.

    This handles the case where an assistant message contains generated images in the
    `images` field (e.g., from image generation models like gemini-2.5-flash-image).
    The images should be converted to inline_data parts in the Gemini format.
    """
    # Create a small test image (1x1 red pixel PNG)
    test_image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    image_data_uri = f"data:image/png;base64,{test_image_base64}"

    # Create messages with assistant message containing images field
    messages = [
        {
            "role": "user",
            "content": "Generate an image of a banana wearing a costume that says LiteLLM",
        },
        {
            "role": "assistant",
            "content": "Here's your banana in a LiteLLM costume!",
            "images": [
                {
                    "image_url": {"url": image_data_uri, "detail": "auto"},
                    "index": 0,
                    "type": "image_url",
                }
            ],
        },
    ]

    # Convert messages to Gemini format
    contents = gemini_convert_messages_with_history(messages=messages)

    # Verify structure
    assert len(contents) == 2, f"Expected 2 content blocks, got {len(contents)}"

    # Verify user message
    assert contents[0]["role"] == "user"
    assert len(contents[0]["parts"]) == 1
    assert (
        contents[0]["parts"][0]["text"]
        == "Generate an image of a banana wearing a costume that says LiteLLM"
    )

    # Verify assistant message
    assert contents[1]["role"] == "model"
    assert (
        len(contents[1]["parts"]) == 2
    ), f"Expected 2 parts (text + image), got {len(contents[1]['parts'])}"

    # Find text part and inline_data part
    text_part = None
    inline_data_part = None
    for part in contents[1]["parts"]:
        if "text" in part:
            text_part = part
        elif "inline_data" in part:
            inline_data_part = part

    # Verify text part
    assert text_part is not None, "Missing text part in assistant message"
    assert text_part["text"] == "Here's your banana in a LiteLLM costume!"

    # Verify inline_data part (image)
    assert inline_data_part is not None, "Missing inline_data part in assistant message"
    inline_data: BlobType = inline_data_part["inline_data"]
    assert "data" in inline_data
    assert "mime_type" in inline_data
    assert inline_data["mime_type"] == "image/png"
    assert inline_data["data"] == test_image_base64


def test_assistant_message_with_multiple_images():
    """Test that assistant messages with multiple images are properly converted."""
    # Create two test images
    test_image1_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    test_image2_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
    image1_data_uri = f"data:image/png;base64,{test_image1_base64}"
    image2_data_uri = f"data:image/jpeg;base64,{test_image2_base64}"

    messages = [
        {"role": "user", "content": "Generate two images"},
        {
            "role": "assistant",
            "content": "Here are your images:",
            "images": [
                {
                    "image_url": {"url": image1_data_uri, "detail": "auto"},
                    "index": 0,
                    "type": "image_url",
                },
                {
                    "image_url": {"url": image2_data_uri, "detail": "high"},
                    "index": 1,
                    "type": "image_url",
                },
            ],
        },
    ]

    # Convert messages to Gemini format
    contents = gemini_convert_messages_with_history(messages=messages)

    # Verify assistant message has 3 parts (1 text + 2 images)
    assert contents[1]["role"] == "model"
    assert len(contents[1]["parts"]) == 3, f"Expected 3 parts (text + 2 images), got {len(contents[1]['parts'])}"

    # Count inline_data parts
    inline_data_parts = [part for part in contents[1]["parts"] if "inline_data" in part]
    assert len(inline_data_parts) == 2, f"Expected 2 inline_data parts, got {len(inline_data_parts)}"

    # Verify first image
    assert inline_data_parts[0]["inline_data"]["mime_type"] == "image/png"
    assert inline_data_parts[0]["inline_data"]["data"] == test_image1_base64

    # Verify second image
    assert inline_data_parts[1]["inline_data"]["mime_type"] == "image/jpeg"
    assert inline_data_parts[1]["inline_data"]["data"] == test_image2_base64


def test_assistant_message_with_images_using_message_object():
    """Test that Message objects with images field are properly converted."""
    # Create a small test image
    test_image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    image_data_uri = f"data:image/png;base64,{test_image_base64}"

    # Create messages using Message object (as returned by LiteLLM)
    user_message = {"role": "user", "content": "Generate an image"}

    assistant_message = Message(
        content="Here's your image!",
        role="assistant",
        tool_calls=None,
        function_call=None,
        images=[
            {
                "image_url": {"url": image_data_uri, "detail": "auto"},
                "index": 0,
                "type": "image_url",
            }
        ],
    )

    messages = [user_message, assistant_message]

    # Convert messages to Gemini format
    contents = gemini_convert_messages_with_history(messages=messages)

    # Verify assistant message has both text and image
    assert contents[1]["role"] == "model"
    assert len(contents[1]["parts"]) == 2

    # Verify image was converted
    inline_data_parts = [part for part in contents[1]["parts"] if "inline_data" in part]
    assert len(inline_data_parts) == 1
    assert inline_data_parts[0]["inline_data"]["mime_type"] == "image/png"
    assert inline_data_parts[0]["inline_data"]["data"] == test_image_base64


def test_assistant_message_with_images_in_conversation_history():
    """
    Test multi-turn conversation where assistant message with images is in history.

    This simulates the real use case where:
    1. User asks for image generation
    2. Assistant generates image (with images field)
    3. User asks follow-up question about the image
    """
    test_image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    image_data_uri = f"data:image/png;base64,{test_image_base64}"

    messages = [
        {"role": "user", "content": "Generate an image of a cat"},
        {
            "role": "assistant",
            "content": "Here's a cat image:",
            "images": [
                {
                    "image_url": {"url": image_data_uri, "detail": "auto"},
                    "index": 0,
                    "type": "image_url",
                }
            ],
        },
        {"role": "user", "content": "Can you make it more colorful?"},
    ]

    # Convert messages to Gemini format
    contents = gemini_convert_messages_with_history(messages=messages)

    # Verify structure: user -> model (with image) -> user
    assert len(contents) == 3
    assert contents[0]["role"] == "user"
    assert contents[1]["role"] == "model"
    assert contents[2]["role"] == "user"

    # Verify assistant message has image in history
    inline_data_parts = [part for part in contents[1]["parts"] if "inline_data" in part]
    assert len(inline_data_parts) == 1
    assert inline_data_parts[0]["inline_data"]["mime_type"] == "image/png"


def test_function_response_has_user_role():
    """
    Test that function response ContentType blocks include role="user".

    Gemini API only accepts two roles: "user" and "model". Function responses
    must be sent with role="user". Previously, LiteLLM omitted the role field
    entirely, causing 400 errors from the Gemini API.

    Fixes: https://github.com/BerriAI/litellm/issues/22003
    Fixes: https://github.com/BerriAI/litellm/issues/20690
    """
    messages = [
        {"role": "user", "content": "What is the weather in Berlin?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Berlin"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc123",
            "content": '{"temperature": "15°C", "condition": "Cloudy"}',
        },
    ]

    contents = gemini_convert_messages_with_history(messages=messages)

    # Expect: user -> model (functionCall) -> user (functionResponse)
    assert len(contents) == 3

    assert contents[0]["role"] == "user"
    assert contents[1]["role"] == "model"
    assert "function_call" in contents[1]["parts"][0]

    # The critical assertion: function response must have role="user"
    assert contents[2]["role"] == "user"
    assert "function_response" in contents[2]["parts"][0]


def test_multi_turn_function_calling_roles():
    """
    Test a full multi-turn function calling conversation produces correct roles.

    Simulates: user asks → model calls tool → tool responds → model answers → user asks again.
    Every content block must have an explicit role of "user" or "model".

    Fixes: https://github.com/BerriAI/litellm/issues/22003
    """
    messages = [
        {"role": "user", "content": "What is the weather in Berlin?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Berlin"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_001",
            "content": '{"temperature": "15°C"}',
        },
        {
            "role": "assistant",
            "content": "The weather in Berlin is 15°C.",
        },
        {"role": "user", "content": "And in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_002",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_002",
            "content": '{"temperature": "18°C"}',
        },
    ]

    contents = gemini_convert_messages_with_history(messages=messages)

    # Every content block must have a valid role
    for i, content in enumerate(contents):
        assert "role" in content, f"Content block {i} missing 'role' field"
        assert content["role"] in (
            "user",
            "model",
        ), f"Content block {i} has invalid role: {content.get('role')}"

    # Verify the function response blocks specifically have role="user"
    for i, content in enumerate(contents):
        for part in content["parts"]:
            if "function_response" in part:
                assert content["role"] == "user", (
                    f"Content block {i} with function_response has role='{content['role']}', expected 'user'"
                )


def test_gemini_thought_signature_preservation_real_response():
    """Test that thought signatures are preserved on the text part if originally there, without dropping or duplicating (real response case)."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )
    from tests.ported.gemini._shim import (
        VertexGeminiConfig,
    )

    real_candidate = {
        "content": {
            "parts": [
                {
                    "text": "I will explain and then list files.",
                    "thoughtSignature": "mock_signature_from_text_part",
                },
                {
                    "functionCall": {
                        "name": "list_files",
                        "args": {},
                    }
                },
            ]
        }
    }

    parts = real_candidate["content"]["parts"]

    content, reasoning_content = (
        VertexGeminiConfig().get_assistant_content_message(parts=parts)
    )
    thought_signatures = (
        VertexGeminiConfig()._extract_thought_signatures_from_parts(
            parts=parts
        )
    )
    functions, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    msg: dict = {"role": "assistant"}
    if content is not None:
        msg["content"] = content
    if tools:
        msg["tool_calls"] = tools
    if functions is not None:
        msg["function_call"] = functions
    if thought_signatures is not None:
        msg["provider_specific_fields"] = {"thought_signatures": thought_signatures}

    converted_real = gemini_convert_messages_with_history(
        messages=[msg],
        model="gemini-2.5-pro",
    )

    assert len(converted_real) == 1
    assert "parts" in converted_real[0]
    parts_out = converted_real[0]["parts"]
    assert len(parts_out) == 2
    assert "text" in parts_out[0]
    assert (
        parts_out[0]["thoughtSignature"] == "mock_signature_from_text_part"
    )
    assert "function_call" in parts_out[1]
    assert "thoughtSignature" not in parts_out[1]


def test_gemini_thought_signature_deduplication_assumed_response():
    """Test that thought signatures are deduplicated and not attached to the text part if already present in the tool call (assumed response case)."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    pr_assumed_msg = {
        "role": "assistant",
        "content": "I will list the directory.",
        "provider_specific_fields": {"thought_signatures": ["mock_signature_63k"]},
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
                "provider_specific_fields": {"thought_signature": "mock_signature_63k"},
            }
        ],
    }

    converted_pr = gemini_convert_messages_with_history(
        messages=[pr_assumed_msg],
        model="gemini-2.5-pro",
    )

    assert len(converted_pr) == 1
    assert "parts" in converted_pr[0]
    parts_out = converted_pr[0]["parts"]
    assert len(parts_out) == 2
    assert "text" in parts_out[0]
    assert "thoughtSignature" not in parts_out[0]
    assert "function_call" in parts_out[1]
    assert parts_out[1]["thoughtSignature"] == "mock_signature_63k"


def test_gemini_thought_signature_pure_text():
    """Test that thought signatures are preserved on the text part for responses with no tool calls."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    msg = {
        "role": "assistant",
        "content": "Hello, I am a model.",
        "provider_specific_fields": {"thought_signatures": ["pure_text_signature"]},
    }

    converted = gemini_convert_messages_with_history(
        messages=[msg],
        model="gemini-2.5-pro",
    )

    assert len(converted) == 1
    assert "parts" in converted[0]
    parts_out = converted[0]["parts"]
    assert len(parts_out) == 1
    assert "text" in parts_out[0]
    assert parts_out[0]["thoughtSignature"] == "pure_text_signature"


def test_gemini_thought_signature_pure_tool_call():
    """Test that thought signatures are preserved on the tool call for responses with no intermediate text."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    msg = {
        "role": "assistant",
        "content": None,
        "provider_specific_fields": {"thought_signatures": ["pure_tool_signature"]},
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
                "provider_specific_fields": {"thought_signature": "pure_tool_signature"},
            }
        ],
    }

    converted = gemini_convert_messages_with_history(
        messages=[msg],
        model="gemini-2.5-pro",
    )

    assert len(converted) == 1
    assert "parts" in converted[0]
    parts_out = converted[0]["parts"]
    assert len(parts_out) == 1
    assert "function_call" in parts_out[0]
    assert parts_out[0]["thoughtSignature"] == "pure_tool_signature"


def test_gemini_distinct_text_and_tool_signatures_are_both_preserved():
    """A text-part signature that differs from the tool-call signature must stay on the text part."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    msg = {
        "role": "assistant",
        "content": "Some analysis.",
        "provider_specific_fields": {"thought_signatures": ["text_signature", "tool_signature"]},
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
                "provider_specific_fields": {"thought_signature": "tool_signature"},
            }
        ],
    }

    parts = gemini_convert_messages_with_history(messages=[msg], model="gemini-2.5-pro")[0]["parts"]

    assert parts[0]["text"] == "Some analysis."
    assert parts[0]["thoughtSignature"] == "text_signature"
    assert "function_call" in parts[1]
    assert parts[1]["thoughtSignature"] == "tool_signature"


def test_gemini_25_text_signature_survives_replay_to_gemini_3():
    """gemini-2.5 history (signed text, unsigned tool call) replayed to gemini-3 keeps the real
    text signature; the dummy signature synthesized for the unsigned tool call must not suppress it."""
    from tests.ported.gemini._shim import (
        get_dummy_thought_signature,
    )
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    msg = {
        "role": "assistant",
        "content": "I will list the directory.",
        "provider_specific_fields": {"thought_signatures": ["real_25_signature"]},
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
            }
        ],
    }

    parts = gemini_convert_messages_with_history(messages=[msg], model="gemini-3-pro")[0]["parts"]

    assert parts[0]["text"] == "I will list the directory."
    assert parts[0]["thoughtSignature"] == "real_25_signature"
    assert "function_call" in parts[1]
    assert parts[1]["thoughtSignature"] == get_dummy_thought_signature()


def test_gemini_function_call_signature_round_trip_no_duplicate():
    """End to end: a gemini-3-style response (unsigned text + signed functionCall) parsed and
    re-serialized sends the signature exactly once, on the function-call part."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )
    from tests.ported.gemini._shim import (
        VertexGeminiConfig,
    )

    response_parts = [
        {"text": "I will calculate the result for you."},
        {
            "functionCall": {"name": "add_numbers", "args": {"a": 17, "b": 25}},
            "thoughtSignature": "signature_from_function_call",
        },
    ]

    config = VertexGeminiConfig()
    content, _ = config.get_assistant_content_message(parts=response_parts)
    thought_signatures = config._extract_thought_signatures_from_parts(
        parts=response_parts
    )
    _, tools, _ = VertexGeminiConfig._transform_parts(
        parts=response_parts, cumulative_tool_call_idx=0, is_function_call=False
    )

    msg = {
        "role": "assistant",
        "content": content,
        "tool_calls": tools,
        "provider_specific_fields": {"thought_signatures": thought_signatures},
    }

    parts = gemini_convert_messages_with_history(messages=[msg], model="gemini-3-pro")[0]["parts"]

    signatures = [p["thoughtSignature"] for p in parts if "thoughtSignature" in p]
    assert signatures == ["signature_from_function_call"]
    assert "thoughtSignature" not in parts[0]
    assert "function_call" in parts[1]


def test_gemini_server_side_tool_signature_not_duplicated_on_text():
    """A signature already re-injected on a server-side toolCall part is not attached to the text part again."""
    from tests.ported.gemini._shim import (
        gemini_convert_messages_with_history,
    )

    msg = {
        "role": "assistant",
        "content": "The weather in Buenos Aires is sunny.",
        "provider_specific_fields": {
            "thought_signatures": ["server_side_signature"],
            "server_side_tool_invocations": [
                {
                    "tool_type": "GOOGLE_SEARCH_WEB",
                    "id": "abc123",
                    "args": {"queries": ["weather Buenos Aires"]},
                    "response": {"weather": "Sunny"},
                    "thought_signature": "server_side_signature",
                }
            ],
        },
    }

    parts = gemini_convert_messages_with_history(messages=[msg], model="gemini-2.5-pro")[0]["parts"]

    text_part = next(p for p in parts if "text" in p)
    assert "thoughtSignature" not in text_part
    tool_call_part = next(p for p in parts if "toolCall" in p)
    assert tool_call_part["thoughtSignature"] == "server_side_signature"


WHITE_PNG: Final = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=")




def _assistant_with_image(url: str) -> Message:
    return Message(
        role="assistant",
        content="Here is the picture",
        images=[{"type": "image_url", "image_url": {"url": url}, "index": 0}],
    )




CLAUDE_THINKING_SIGNATURE: Final = "EqQBCkYIBxgCKkCfQ2x0b3VkZS1zaWduYXR1cmUtbm90LW1pbnRlZC1ieS1nZW1pbmkSDJ3lXf5sD+QVqpFQmRoM"


def _parts_of(contents: Sequence[ContentType]) -> list[PartType]:
    return list(chain.from_iterable(content["parts"] for content in contents))


def test_thinking_block_signature_is_not_forwarded_to_gemini() -> None:
    thinking: Final = "The user wants the capital of France."
    messages: Final = [
        {"role": "user", "content": "Capital of France?"},
        {
            "role": "assistant",
            "content": "Paris.",
            "reasoning_content": thinking,
            "thinking_blocks": [{"type": "thinking", "thinking": thinking, "signature": CLAUDE_THINKING_SIGNATURE}],
        },
        {"role": "user", "content": "And of Spain?"},
    ]

    parts: Final = _parts_of(gemini_convert_messages_with_history(messages=messages, model="gemini-3.8-flash"))

    assert all("thoughtSignature" not in part for part in parts)
    assert [part for part in parts if part.get("text") == thinking] == [{"thought": True, "text": thinking}]




def _generated_image(data: str, thought_signature: str | None = None) -> Mapping[str, object]:
    signature_fields: Final = {} if thought_signature is None else {"thought_signature": thought_signature}
    return {
        "image_url": {"url": f"data:image/png;base64,{data}", "detail": "auto"},
        "index": 0,
        "type": "image_url",
        **({"provider_specific_fields": signature_fields} if signature_fields else {}),
    }


def _part_label(part: PartType) -> str:
    if "text" in part:
        return part["text"]
    if "inline_data" in part:
        return part["inline_data"]["data"]
    return part["function_call"]["name"]


def _model_turn_signatures(
    assistant_message: Mapping[str, object],
    *,
    drop_params: bool = False,
    model: str = "gemini-3.1-flash-image",
    custom_llm_provider: str | None = None,
) -> tuple[tuple[str, str | None], ...]:
    contents: Final = gemini_convert_messages_with_history(
        messages=[{"role": "user", "content": "Draw a cat"}, assistant_message],
        model=model,
        litellm_params={"drop_params": True} if drop_params else None,
        custom_llm_provider=custom_llm_provider,
    )
    return tuple((_part_label(part), part.get("thoughtSignature")) for part in contents[1]["parts"])


@pytest.mark.parametrize(
    ("assistant_message", "expected"),
    [
        pytest.param(
            {
                "role": "assistant",
                "content": None,
                "images": [_generated_image("Y2F0", "sig-cat")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
            },
            (("Y2F0", "sig-cat"),),
            id="image-only",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [_generated_image("Y2F0", "sig-cat")],
                "provider_specific_fields": {"thought_signatures": ["sig-text", "sig-cat"]},
            },
            (("Here is your cat.", "sig-text"), ("Y2F0", "sig-cat"),),
            id="signed-text-and-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [_generated_image("Y2F0", "sig-cat")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
            },
            (("Here is your cat.", None), ("Y2F0", "sig-cat"),),
            id="unsigned-text-signed-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Here is your cat."}],
                "images": [_generated_image("Y2F0", "sig-cat")],
                "provider_specific_fields": {"thought_signatures": ["sig-text", "sig-cat"]},
            },
            (("Here is your cat.", None), ("Y2F0", "sig-cat"),),
            id="list-content",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": None,
                "images": [_generated_image("ZHJhZnQ="), _generated_image("ZmluYWw=", "sig-final")],
                "provider_specific_fields": {"thought_signatures": ["sig-thought", "sig-final"]},
            },
            (("ZHJhZnQ=", None), ("ZmluYWw=", "sig-final"),),
            id="unsigned-draft-before-signed-final",
        ),
    ],
)
def test_assistant_image_replays_its_own_thought_signature(
    assistant_message: Mapping[str, object], expected: tuple[tuple[str, str | None], ...]
) -> None:
    assert _model_turn_signatures(assistant_message) == expected


@pytest.mark.parametrize(
    ("assistant_message", "expected"),
    [
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-text", "sig-cat"]},
            },
            (("Here is your cat.", "sig-text"), ("Y2F0", "sig-cat"),),
            id="signed-text-and-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-text"]},
            },
            (("Here is your cat.", "sig-text"), ("Y2F0", None),),
            id="streamed-history-signature-stays-on-text",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": None,
                "images": [_generated_image("ZHJhZnQ="), _generated_image("ZmluYWw=")],
                "provider_specific_fields": {"thought_signatures": ["sig-final"]},
            },
            (("ZHJhZnQ=", None), ("ZmluYWw=", "sig-final"),),
            id="image-only-right-aligned",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here are both versions.",
                "images": [_generated_image("ZHJhZnQ="), _generated_image("ZmluYWw=")],
                "provider_specific_fields": {"thought_signatures": ["sig-text", "sig-final"]},
            },
            (("Here are both versions.", "sig-text"), ("ZHJhZnQ=", None), ("ZmluYWw=", "sig-final"),),
            id="text-signature-not-given-to-draft",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Here is your cat."}],
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-text"]},
            },
            (("Here is your cat.", None), ("Y2F0", None)),
            id="list-content-text-signature-not-given-to-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [],
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
            },
            (("Y2F0", "sig-cat"),),
            id="empty-list-content-leaves-signature-for-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "",
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
            },
            (("", None), ("Y2F0", "sig-cat")),
            id="empty-string-content-leaves-signature-for-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
            },
            (("", None), ("Y2F0", "sig-cat")),
            id="empty-list-text-leaves-signature-for-image",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Drawing it now.",
                "images": [_generated_image("Y2F0")],
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "save_image", "arguments": "{}"},
                        "provider_specific_fields": {"thought_signature": "sig-tool"},
                    }
                ],
                "provider_specific_fields": {"thought_signatures": ["sig-text", "sig-cat", "sig-tool"]},
            },
            (("Drawing it now.", "sig-text"), ("Y2F0", "sig-cat"), ("save_image", "sig-tool"),),
            id="tool-call-signature-stays-on-tool-call",
        ),
    ],
)
def test_assistant_image_history_without_per_image_signature_uses_message_signatures(
    assistant_message: Mapping[str, object], expected: tuple[tuple[str, str | None], ...]
) -> None:
    assert _model_turn_signatures(assistant_message) == expected


def test_assistant_image_item_without_url_takes_no_history_signature() -> None:
    assistant_message: Final = {
        "role": "assistant",
        "content": None,
        "images": [_generated_image("Y2F0"), {"image_url": {"url": ""}, "index": 1, "type": "image_url"}],
        "provider_specific_fields": {"thought_signatures": ["sig-earlier", "sig-cat"]},
    }

    assert _model_turn_signatures(assistant_message) == (("Y2F0", "sig-cat"),)


@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [_generated_image("Y2F0", "sig-cat")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat", {"bad": 1}]},
            },
            id="non-string-thought-signature",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [{"image_url": {"url": 123}, "index": 0, "type": "image_url"}],
            },
            id="non-string-image-url",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [{**_generated_image("Y2F0"), "provider_specific_fields": {"thought_signature": 123}}],
            },
            id="non-string-image-thought-signature",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [{"image_url": 123, "index": 0, "type": "image_url"}],
            },
            id="non-object-image-url",
        ),
        pytest.param(
            {"role": "assistant", "content": "Here is your cat.", "images": ["data:image/png;base64,Y2F0"]},
            id="non-object-image-entry",
        ),
    ],
)
@pytest.mark.parametrize("custom_llm_provider", ["gemini"])
def test_malformed_assistant_image_history_answers_bad_request(
    assistant_message: Mapping[str, object], custom_llm_provider: str
) -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        _model_turn_signatures(assistant_message, custom_llm_provider=custom_llm_provider)
    assert exc_info.value.llm_provider == custom_llm_provider




@pytest.mark.parametrize(
    ("assistant_message", "expected"),
    [
        pytest.param(
            {
                "role": "assistant",
                "content": "Here is your cat.",
                "images": [_generated_image("Y2F0", "sig-cat")],
                "provider_specific_fields": {"thought_signatures": ["sig-text", "sig-cat"]},
            },
            (("Here is your cat.", "sig-text"), ("Y2F0", None)),
            id="own-image-signature",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "",
                "images": [_generated_image("Y2F0")],
                "provider_specific_fields": {"thought_signatures": ["sig-cat"]},
            },
            (("", "sig-cat"), ("Y2F0", None)),
            id="history-saved-before-per-image-signatures",
        ),
    ],
)
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        pytest.param("gemini-3.8-flash", "vertex_ai", id="vertex-text-model"),
        pytest.param("gemini-3.8-flash", "gemini", id="ai-studio-text-model"),
        pytest.param("4567890123456789012", "vertex_ai", id="unlisted-tuned-endpoint"),
    ],
)
def test_assistant_image_signatures_are_only_sent_to_an_image_model(
    assistant_message: Mapping[str, object],
    expected: tuple[tuple[str, str | None], ...],
    model: str,
    custom_llm_provider: str,
) -> None:
    assert _model_turn_signatures(assistant_message, model=model, custom_llm_provider=custom_llm_provider) == expected


def test_assistant_image_with_string_image_url_keeps_its_signature() -> None:
    assistant_message: Final = {
        "role": "assistant",
        "content": None,
        "images": [{**_generated_image("Y2F0", "sig-cat"), "image_url": "data:image/png;base64,Y2F0"}],
    }

    assert _model_turn_signatures(assistant_message) == (("Y2F0", "sig-cat"),)




@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param(
            {"role": "assistant", "content": "", "provider_specific_fields": {"thought_signatures": ["sig-text"]}},
            id="empty-string",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "thinking",
                "provider_specific_fields": {"thought_signatures": ["sig-text"]},
            },
            id="empty-string-with-reasoning",
        ),
    ],
)
def test_empty_text_reply_without_images_keeps_its_thought_signature(assistant_message: Mapping[str, object]) -> None:
    assert _model_turn_signatures(assistant_message, model="gemini-3.8-flash")[-1] == ("", "sig-text")


def _get_time_call(tool_call_id: str | None, name: str = "get_time") -> Mapping[str, object]:
    return {"id": tool_call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _assistant_calling(*tool_calls: Mapping[str, object]) -> Mapping[str, object]:
    return {"role": "assistant", "content": None, "tool_calls": list(tool_calls)}


def _function_call_parts(parts: Sequence[PartType]) -> Sequence[PartType]:
    return [part for part in parts if "function_call" in part]


def _function_response_parts(parts: Sequence[PartType]) -> Sequence[PartType]:
    return [part for part in parts if "function_response" in part]


@pytest.mark.parametrize(
    "assistant_messages",
    [
        pytest.param(
            [_assistant_calling(_get_time_call("call_1"), _get_time_call("call_2"))],
            id="parallel calls in one assistant message",
        ),
        pytest.param(
            [
                _assistant_calling(_get_time_call("call_1")),
                _assistant_calling(_get_time_call("call_2")),
            ],
            id="calls split across consecutive assistant messages",
        ),
        pytest.param(
            [
                _assistant_calling(
                    {"id": "call_custom", "type": "custom", "custom": {"name": "notes", "input": "remember"}},
                    _get_time_call("call_1"),
                    _get_time_call("call_2"),
                )
            ],
            id="non-function tool call before the parallel calls",
        ),
    ],
)
def test_gemini_2_keeps_identical_calls_with_distinct_ids(assistant_messages: Sequence[Mapping[str, object]]) -> None:
    messages: Final = [
        {"role": "user", "content": "What time is it? Ask twice."},
        *assistant_messages,
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00"},
        {"role": "tool", "tool_call_id": "call_2", "content": "12:01"},
    ]

    contents: Final = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")

    get_time: Final = {"function_call": {"name": "get_time", "args": {}}}
    assert contents == [
        {"role": "user", "parts": [{"text": "What time is it? Ask twice."}]},
        {"role": "model", "parts": [get_time, get_time]},
        {
            "role": "user",
            "parts": [
                {"function_response": {"name": "get_time", "response": {"content": "12:00"}}},
                {"function_response": {"name": "get_time", "response": {"content": "12:01"}}},
            ],
        },
    ], f"each tool call id must keep its own functionCall, got {contents}"




def test_gemini_3_keeps_identical_parallel_calls_with_their_ids_and_signature() -> None:
    signed_call: Final = {**_get_time_call("call_1"), "provider_specific_fields": {"thought_signature": "c2lnX2E="}}
    messages: Final = [
        {"role": "user", "content": "What time is it? Ask twice."},
        _assistant_calling(signed_call, _get_time_call("call_2")),
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00"},
        {"role": "tool", "tool_call_id": "call_2", "content": "12:01"},
    ]

    parts: Final = _parts_of(gemini_convert_messages_with_history(messages=messages, model="gemini-3.8-flash"))

    assert _function_call_parts(parts) == [
        {"function_call": {"name": "get_time", "args": {}, "id": "call_1"}, "thoughtSignature": "c2lnX2E="},
        {"function_call": {"name": "get_time", "args": {}, "id": "call_2"}},
    ], f"the signature must stay on the first call only, got {parts}"
    assert _function_response_parts(parts) == [
        {"function_response": {"name": "get_time", "response": {"content": "12:00"}, "id": "call_1"}},
        {"function_response": {"name": "get_time", "response": {"content": "12:01"}, "id": "call_2"}},
    ], f"expected both responses with their ids, got {parts}"


@pytest.mark.parametrize(
    ("assistant_messages", "expected_call_names"),
    [
        pytest.param(
            [
                _assistant_calling(_get_time_call("call_1")),
                _assistant_calling(_get_time_call("call_1")),
            ],
            ["get_time"],
            id="same id replayed in consecutive assistant messages",
        ),
        pytest.param(
            [_assistant_calling(_get_time_call("call_1"), _get_time_call("call_1"))],
            ["get_time"],
            id="same id repeated in one assistant message",
        ),
        pytest.param(
            [_assistant_calling(_get_time_call(""), _get_time_call(""))],
            ["get_time"],
            id="empty ids",
        ),
        pytest.param(
            [_assistant_calling(_get_time_call(None), _get_time_call(None))],
            ["get_time"],
            id="missing ids",
        ),
        pytest.param(
            [
                _assistant_calling(_get_time_call("call_1")),
                _assistant_calling(_get_time_call(None)),
            ],
            ["get_time"],
            id="call without id after an identical call with id",
        ),
        pytest.param(
            [
                {"role": "assistant", "content": None, "function_call": {"name": "get_time", "arguments": "{}"}},
                {"role": "assistant", "content": None, "function_call": {"name": "get_time", "arguments": "{}"}},
            ],
            ["get_time"],
            id="legacy function_call replayed",
        ),
        pytest.param(
            [
                _assistant_calling(_get_time_call("call_1")),
                _assistant_calling(_get_time_call("call_1", name="get_date")),
            ],
            ["get_time", "get_date"],
            id="same id with different content",
        ),
    ],
)
def test_gemini_2_dedup_of_calls_without_a_new_id_is_unchanged(
    assistant_messages: Sequence[Mapping[str, object]], expected_call_names: Sequence[str]
) -> None:
    messages: Final = [{"role": "user", "content": "What time is it?"}, *assistant_messages]

    contents: Final = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")

    assert contents == [
        {"role": "user", "parts": [{"text": "What time is it?"}]},
        {"role": "model", "parts": [{"function_call": {"name": name, "args": {}}} for name in expected_call_names]},
    ], f"calls that repeat a seen id or carry no id keep the existing dedup, got {contents}"



def _placeholder_signature() -> str:
    from tests.ported.gemini._shim import get_dummy_thought_signature

    return get_dummy_thought_signature()


@pytest.mark.parametrize(
    ("model", "tool_call_ids", "expected_call_parts"),
    [
        pytest.param(
            "gemini-2.5-flash",
            ("call_x__thought__c2lnMQ==", "call_x__thought__c2lnMg=="),
            [{"function_call": {"name": "get_time", "args": {}}, "thoughtSignature": "c2lnMQ=="}],
            id="gemini-2.5 same id with two embedded signatures",
        ),
        pytest.param(
            "gemini-3.8-flash",
            ("call_x__thought__c2lnMQ==", "call_x__thought__c2lnMg=="),
            [{"function_call": {"name": "get_time", "args": {}, "id": "call_x"}, "thoughtSignature": "c2lnMQ=="}],
            id="gemini-3 same id with two embedded signatures",
        ),
        pytest.param(
            "gemini-2.5-flash",
            ("call_x", "call_x__thought__c2lnMQ=="),
            [{"function_call": {"name": "get_time", "args": {}}}],
            id="gemini-2.5 plain id then its signed form",
        ),
        pytest.param(
            "gemini-3.8-flash",
            ("call_x", "call_x__thought__c2lnMQ=="),
            [
                {
                    "function_call": {"name": "get_time", "args": {}, "id": "call_x"},
                    "thoughtSignature": _placeholder_signature(),
                }
            ],
            id="gemini-3 plain id then its signed form",
        ),
        pytest.param(
            "gemini-2.5-flash",
            ("call_a__thought__c2lnMQ==", "call_b__thought__c2lnMg=="),
            [
                {"function_call": {"name": "get_time", "args": {}}, "thoughtSignature": "c2lnMQ=="},
                {"function_call": {"name": "get_time", "args": {}}, "thoughtSignature": "c2lnMg=="},
            ],
            id="gemini-2.5 distinct ids with embedded signatures",
        ),
        pytest.param(
            "gemini-3.8-flash",
            ("call_a__thought__c2lnMQ==", "call_b__thought__c2lnMg=="),
            [
                {"function_call": {"name": "get_time", "args": {}, "id": "call_a"}, "thoughtSignature": "c2lnMQ=="},
                {"function_call": {"name": "get_time", "args": {}, "id": "call_b"}, "thoughtSignature": "c2lnMg=="},
            ],
            id="gemini-3 distinct ids with embedded signatures",
        ),
    ],
)
def test_calls_whose_ids_embed_thought_signatures_dedup_by_their_call_id(
    model: str, tool_call_ids: Sequence[str], expected_call_parts: Sequence[Mapping[str, object]]
) -> None:
    messages: Final = [
        {"role": "user", "content": "What time is it?"},
        *(_assistant_calling(_get_time_call(tool_call_id)) for tool_call_id in tool_call_ids),
    ]

    parts: Final = _parts_of(gemini_convert_messages_with_history(messages=messages, model=model))

    assert _function_call_parts(parts) == expected_call_parts, (
        f"a call id replayed with a different embedded signature must be sent once, got {parts}"
    )


# litellm's ``extract_file_data`` is literllm's ``audio.read_file`` plus the multipart part
# the transcription request sends (httpx guesses a content type from the filename).
def _sent_file(wire, file):
    import literllm as _literllm

    wire.reply(json={"text": "ok"})
    _literllm.transcription(model="openai/whisper-1", file=file, api_key="k", api_base=wire.url + "/v1", response_format="json")
    filename, content_type, content = wire.requests[-1].multipart()["file"]
    return {"filename": filename, "content_type": content_type, "content": content}


def test_extract_file_data_with_path_object(wire, tmp_path):
    path = tmp_path / "speech.mp3"
    path.write_bytes(b"fake mp3 content")
    extracted = _sent_file(wire, path)
    assert extracted["filename"].endswith(".mp3")
    assert extracted["content_type"] == "audio/mpeg"
    assert extracted["content"] == b"fake mp3 content"


def test_extract_file_data_with_pathlib_path(wire, tmp_path):
    path = tmp_path / "speech.wav"
    path.write_bytes(b"fake wav content")
    extracted = _sent_file(wire, path)
    assert extracted["filename"].endswith(".wav")
    assert extracted["content_type"] in ["audio/wav", "audio/x-wav"]
    assert extracted["content"] == b"fake wav content"


def test_extract_file_data_with_tuple_format(wire):
    extracted = _sent_file(wire, ("test_audio.mp3", b"test audio content", "audio/mpeg"))
    assert extracted == {"filename": "test_audio.mp3", "content": b"test audio content", "content_type": "audio/mpeg"}


def test_extract_file_data_fallback_to_octet_stream(wire, tmp_path):
    path = tmp_path / "unknown.xyz123"
    path.write_bytes(b"unknown content")
    extracted = _sent_file(wire, path)
    assert extracted["filename"].endswith(".xyz123")
    assert extracted["content_type"] == "application/octet-stream"
