"""Ports of litellm's tests/unit/llms/vertex_ai/gemini/test_vertex_and_google_ai_studio_gemini.py
(Google AI Studio behavior only), pinned to litellm 1.113.3's expected values."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import pytest

import literllm
from literllm.providers import gemini

KEY = "test-key"


def _base(wire):
    return wire.url + "/v1beta"


def _response(payload, model="gemini-2.5-flash"):
    return gemini.chat_response(model, payload)


def _usage(meta, candidates=None):
    payload = {"usageMetadata": meta}
    if candidates is not None:
        payload["candidates"] = candidates
    return _response(payload).usage


def _schema(value, model):
    config = {}
    gemini._response_schema(value, model, config)
    return config


def _stream(model, events, params=None):
    stream = gemini.ChatStream(model, params=params)
    chunks = []
    for event in events:
        chunks += stream.feed("data: " + json.dumps(event))
    # A single parsed chunk (litellm's chunk_parser) has no finish to end the stream on.
    return chunks + (stream.finish() if stream.finished else [])


def _ok_reply(text="Ready"):
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }


# ---------------------------------------------------------------- response_format


def test_vertex_ai_response_schema_dict():
    value = {
        "type": "json_schema",
        "json_schema": {
            "name": "math_reasoning",
            "schema": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"thought": {"type": "string"}, "output": {"type": "string"}},
                            "required": ["thought", "output"],
                            "additionalProperties": False,
                        },
                    },
                    "final_answer": {"type": "string"},
                },
                "required": ["steps", "final_answer"],
                "additionalProperties": False,
            },
            "strict": False,
        },
    }
    original = deepcopy(value)
    schema = _schema(value, "gemini-1.5-flash")["response_schema"]
    assert schema["propertyOrdering"] == ["steps", "final_answer"]
    assert schema["properties"]["steps"]["items"]["propertyOrdering"] == ["thought", "output"]
    assert "strict" not in schema
    assert "additionalProperties" not in schema
    assert schema == {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"thought": {"type": "string"}, "output": {"type": "string"}},
                    "required": ["thought", "output"],
                    "propertyOrdering": ["thought", "output"],
                },
            },
            "final_answer": {"type": "string"},
        },
        "required": ["steps", "final_answer"],
        "propertyOrdering": ["steps", "final_answer"],
    }
    assert value == original


# pydantic's model_json_schema() for litellm's MathReasoning test model.
MATH_REASONING = {
    "type": "json_schema",
    "json_schema": {
        "name": "MathReasoning",
        "schema": {
            "$defs": {
                "Step": {
                    "properties": {
                        "thought": {"title": "Thought", "type": "string"},
                        "output": {"title": "Output", "type": "string"},
                    },
                    "required": ["thought", "output"],
                    "title": "Step",
                    "type": "object",
                }
            },
            "properties": {
                "steps": {"items": {"$ref": "#/$defs/Step"}, "title": "Steps", "type": "array"},
                "final_answer": {"title": "Final Answer", "type": "string"},
            },
            "required": ["steps", "final_answer"],
            "title": "MathReasoning",
            "type": "object",
        },
        "strict": True,
    },
}


def test_vertex_ai_response_schema_defs():
    schema = _schema(deepcopy(MATH_REASONING), "gemini-1.5-flash")["response_schema"]
    assert "$defs" not in schema
    assert schema == {
        "title": "MathReasoning",
        "type": "object",
        "properties": {
            "steps": {
                "title": "Steps",
                "type": "array",
                "items": {
                    "title": "Step",
                    "type": "object",
                    "properties": {
                        "thought": {"title": "Thought", "type": "string"},
                        "output": {"title": "Output", "type": "string"},
                    },
                    "required": ["thought", "output"],
                    "propertyOrdering": ["thought", "output"],
                },
            },
            "final_answer": {"title": "Final Answer", "type": "string"},
        },
        "required": ["steps", "final_answer"],
        "propertyOrdering": ["steps", "final_answer"],
    }


def test_vertex_ai_response_json_schema_preserves_refs_for_gemini_2():
    config = _schema(deepcopy(MATH_REASONING), "gemini-2.5-flash")
    assert "response_json_schema" in config
    assert "$defs" in config["response_json_schema"]


def test_vertex_ai_response_json_schema_for_gemini_2():
    config = _schema(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "test_schema",
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            },
        },
        "gemini-2.0-flash",
    )
    assert "response_json_schema" in config
    assert "response_schema" not in config
    schema = config["response_json_schema"]
    assert schema["type"] == "object"
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["age"]["type"] == "integer"
    assert "propertyOrdering" not in schema
    assert schema.get("additionalProperties") is False


def test_vertex_ai_response_schema_for_old_models():
    config = _schema(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "test_schema",
                "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
            },
        },
        "gemini-1.5-flash",
    )
    assert "response_schema" in config
    assert "response_json_schema" not in config


def test_vertex_ai_retain_property_ordering():
    config = _schema(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "math_reasoning",
                "schema": {
                    "type": "object",
                    "properties": {"output": {"type": "string"}, "thought": {"type": "string"}},
                    "propertyOrdering": ["thought", "output"],
                },
            },
        },
        "gemini-1.5-flash",
    )
    assert config["response_schema"]["propertyOrdering"] == ["thought", "output"]


# ---------------------------------------------------------------- response parts


def test_vertex_ai_thinking_output_part():
    message = _response(
        {
            "candidates": [{"content": {"parts": [{"thought": True, "text": "I'm thinking..."}, {"text": "Hello world"}]}}],
            "usageMetadata": {},
        }
    ).choices[0].message
    assert message.content == "Hello world"
    assert message.reasoning_content == "I'm thinking..."


def test_vertex_ai_empty_content():
    message = _response(
        {
            "candidates": [{"content": {"parts": [{"functionCall": {"name": "get_current_weather", "args": {}}}]}}],
            "usageMetadata": {},
        }
    ).choices[0].message
    assert message.content is None
    assert getattr(message, "reasoning_content", None) is None


# ---------------------------------------------------------------- usage


@pytest.mark.parametrize(
    "usage_metadata, expected",
    [
        (
            {"promptTokenCount": 10, "candidatesTokenCount": 10, "totalTokenCount": 20, "thoughtsTokenCount": 5},
            (10, 10, 20),
        ),
        (
            {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 20, "thoughtsTokenCount": 5},
            (10, 10, 20),
        ),
        (
            {
                "promptTokenCount": 4647,
                "candidatesTokenCount": 1495,
                "totalTokenCount": 29426,
                "thoughtsTokenCount": 10785,
                "toolUsePromptTokenCount": 12499,
            },
            (17146, 12280, 29426),
        ),
    ],
)
def test_vertex_ai_candidate_token_count_inclusive(usage_metadata, expected):
    usage = _usage(usage_metadata)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == expected


def test_vertex_ai_grounded_usage_surfaces_tool_use_tokens():
    usage = _usage(
        {
            "promptTokenCount": 4647,
            "candidatesTokenCount": 1495,
            "totalTokenCount": 29426,
            "thoughtsTokenCount": 10785,
            "toolUsePromptTokenCount": 12499,
        }
    )
    assert usage.prompt_tokens + usage.completion_tokens == usage.total_tokens
    assert usage.prompt_tokens_details.tool_use_tokens == 12499


def test_vertex_ai_non_grounded_usage_omits_tool_use_tokens():
    usage = _usage({"promptTokenCount": 10, "candidatesTokenCount": 10, "totalTokenCount": 20})
    assert usage.prompt_tokens == 10
    assert not hasattr(usage.prompt_tokens_details, "tool_use_tokens")


SEARCH_TOOL_USE = {
    "promptTokenCount": 19,
    "candidatesTokenCount": 304,
    "thoughtsTokenCount": 122,
    "toolUsePromptTokenCount": 142,
    "totalTokenCount": 587,
}
URL_CONTEXT_CANDIDATE = {
    "urlContextMetadata": {"urlMetadata": []},
    "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://example.com", "title": "Example"}}]},
}
MAPS_CANDIDATE = {
    "groundingMetadata": {"groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}]}
}


def test_response_has_search_grounding_detection():
    # Observable through usage: billable grounding keeps tool-use tokens out of prompt_tokens.
    meta = {"promptTokenCount": 1, "candidatesTokenCount": 1, "toolUsePromptTokenCount": 5, "totalTokenCount": 7}
    grounded = lambda candidates: _usage(meta, candidates).prompt_tokens == 1  # noqa: E731
    assert grounded([{"groundingMetadata": {"webSearchQueries": ["latest nobel physics"]}}]) is True
    assert grounded([URL_CONTEXT_CANDIDATE]) is False
    assert grounded([{"groundingMetadata": {"webSearchQueries": []}}]) is False
    assert grounded([]) is False
    assert grounded(None) is False
    assert grounded([MAPS_CANDIDATE]) is True


def test_vertex_ai_maps_grounding_tool_use_tokens_excluded_from_prompt_tokens():
    usage = _usage(
        {"promptTokenCount": 15, "candidatesTokenCount": 100, "toolUsePromptTokenCount": 120, "totalTokenCount": 235},
        [MAPS_CANDIDATE],
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (15, 100, 235)
    assert usage.prompt_tokens_details.tool_use_tokens == 120


def test_vertex_ai_maps_grounding_sets_google_maps_grounding_requests_non_streaming():
    usage = _response(
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": "Here are some coffee shops"}], "role": "model"},
                    "finishReason": "STOP",
                    "groundingMetadata": {**MAPS_CANDIDATE["groundingMetadata"], "groundingSupports": []},
                }
            ],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 100, "totalTokenCount": 115},
        }
    ).usage
    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
    assert not hasattr(usage.prompt_tokens_details, "web_search_requests")


def test_vertex_ai_search_grounding_tool_use_tokens_excluded_from_prompt_tokens():
    usage = _usage(SEARCH_TOOL_USE, [{"groundingMetadata": {"webSearchQueries": ["latest nobel physics"]}}])
    assert usage.prompt_tokens == 19
    assert usage.completion_tokens == 304 + 122
    assert usage.total_tokens == 587
    assert usage.prompt_tokens_details.tool_use_tokens == 142
    assert usage.total_tokens - usage.prompt_tokens - usage.completion_tokens == 142


def test_vertex_ai_url_context_tool_use_tokens_billed_as_input_tokens():
    usage = _usage(SEARCH_TOOL_USE, [URL_CONTEXT_CANDIDATE])
    assert usage.prompt_tokens == 19 + 142
    assert usage.completion_tokens == 304 + 122
    assert usage.total_tokens == 587
    assert usage.prompt_tokens_details.tool_use_tokens == 142
    assert usage.total_tokens - usage.prompt_tokens - usage.completion_tokens == 0


TOOL_USE_WITH_DETAILS = {
    "promptTokenCount": 23,
    "candidatesTokenCount": 10,
    "toolUsePromptTokenCount": 14115,
    "totalTokenCount": 14148,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 23}],
    "toolUsePromptTokensDetails": [{"modality": "TEXT", "tokenCount": 14115}],
}


def _input_rate():
    return literllm.model_cost["gemini/gemini-2.5-flash"]["input_cost_per_token"]


def test_url_context_tool_use_tokens_are_priced_as_input():
    usage = _usage(TOOL_USE_WITH_DETAILS, [URL_CONTEXT_CANDIDATE])
    assert usage.prompt_tokens == 23 + 14115
    assert usage.prompt_tokens_details.text_tokens == usage.prompt_tokens
    prompt_cost, _ = literllm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == usage.prompt_tokens * _input_rate()


def test_search_grounding_tool_use_tokens_stay_unpriced():
    usage = _usage(TOOL_USE_WITH_DETAILS, [{"groundingMetadata": {"webSearchQueries": ["latest nobel physics"]}}])
    assert usage.prompt_tokens == 23
    assert usage.prompt_tokens_details.text_tokens == 23
    prompt_cost, _ = literllm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == 23 * _input_rate()


def test_missing_prompt_tokens_details_still_prices_the_full_prompt():
    meta = {k: v for k, v in TOOL_USE_WITH_DETAILS.items() if "Details" not in k}
    usage = _usage(meta, [URL_CONTEXT_CANDIDATE])
    assert usage.prompt_tokens == 23 + 14115
    assert usage.prompt_tokens_details.text_tokens is None
    prompt_cost, _ = literllm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == usage.prompt_tokens * _input_rate()


# ---------------------------------------------------------------- streaming chunks


def _hidden_usage(chunks):
    return next(c._hidden_params["usage"] for c in chunks if "usage" in c._hidden_params)


def test_streaming_chunk_includes_reasoning_tokens():
    chunks = _stream(
        "gemini-2.5-flash",
        [
            {
                "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 7,
                    "totalTokenCount": 12,
                    "thoughtsTokenCount": 3,
                },
            }
        ],
    )
    usage = _hidden_usage(chunks)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (5, 7, 12)
    assert usage.completion_tokens_details.reasoning_tokens == 3


def test_streaming_chunk_includes_reasoning_content():
    chunks = _stream(
        "gemini-2.5-flash",
        [
            {
                "candidates": [{"content": {"parts": [{"text": "I'm thinking through the problem...", "thought": True}]}}],
                "usageMetadata": {},
            }
        ],
    )
    assert chunks[0].choices[0].delta.content is None
    assert chunks[0].choices[0].delta.reasoning_content == "I'm thinking through the problem..."


TOOL_CALL_PART = {
    "functionCall": {"name": "get_current_time", "args": {"timezone": "America/New_York"}},
    "thoughtSignature": "EsEDCr4DAdHtim...",
}
TOOL_CALL_USAGE = {"promptTokenCount": 68, "candidatesTokenCount": 120, "totalTokenCount": 188}


def test_streaming_chunk_with_tool_calls_and_thought_includes_reasoning_content():
    chunks = _stream(
        "gemini-2.5-flash",
        [
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Let me think about how to get the time...", "thought": True}, TOOL_CALL_PART]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": TOOL_CALL_USAGE,
            }
        ],
    )
    delta = chunks[0].choices[0].delta
    assert delta.reasoning_content == "Let me think about how to get the time..."
    assert len(delta.tool_calls) == 1
    assert delta.tool_calls[0].function.name == "get_current_time"


def test_streaming_chunk_with_tool_calls_no_thought_no_reasoning_content():
    chunks = _stream(
        "gemini-2.5-flash",
        [{"candidates": [{"content": {"parts": [TOOL_CALL_PART]}, "finishReason": "STOP"}], "usageMetadata": TOOL_CALL_USAGE}],
    )
    delta = chunks[0].choices[0].delta
    assert getattr(delta, "reasoning_content", None) is None
    assert len(delta.tool_calls) == 1
    assert delta.tool_calls[0].function.name == "get_current_time"


# ---------------------------------------------------------------- finish reasons

DOCUMENTED_FINISH_REASONS = frozenset(
    {
        "FINISH_REASON_UNSPECIFIED", "STOP", "MAX_TOKENS", "CONTINUATION", "SAFETY", "RECITATION", "LANGUAGE",
        "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MALFORMED_FUNCTION_CALL", "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT", "TOO_MANY_TOOL_CALLS", "MALFORMED_RESPONSE", "NO_IMAGE", "IMAGE_RECITATION",
        "IMAGE_OTHER", "ESCALATION", "UNEXPECTED_TOOL_CALL", "MISSING_THOUGHT_SIGNATURE",
    }
)


def _finish(native):
    return _response(
        {"candidates": [{"content": {"parts": [{"text": "x"}]}, "finishReason": native}], "usageMetadata": {}}
    ).choices[0].finish_reason


def test_check_finish_reason():
    for native, mapped in gemini.FINISH_REASONS.items():
        assert _finish(native) == mapped


def test_every_documented_gemini_finish_reason_has_an_explicit_mapping():
    assert set(gemini.FINISH_REASONS) == DOCUMENTED_FINISH_REASONS


def test_finish_reason_unspecified_and_malformed_function_call():
    m = gemini.FINISH_REASONS
    assert m["FINISH_REASON_UNSPECIFIED"] == "stop"
    assert _finish("FINISH_REASON_UNSPECIFIED") == "stop"
    assert m["MALFORMED_FUNCTION_CALL"] == "stop"
    assert _finish("MALFORMED_FUNCTION_CALL") == "stop"
    assert m["TOO_MANY_TOOL_CALLS"] == "stop"
    assert m["MALFORMED_RESPONSE"] == "stop"
    assert m["NO_IMAGE"] == "content_filter"
    assert m["IMAGE_RECITATION"] == "content_filter"
    assert m["IMAGE_OTHER"] == "content_filter"
    assert m["ESCALATION"] == "content_filter"
    assert m["UNEXPECTED_TOOL_CALL"] == "stop"
    assert m["MISSING_THOUGHT_SIGNATURE"] == "stop"


# ---------------------------------------------------------------- usage by modality


def test_vertex_ai_usage_metadata_response_token_count():
    usage = _usage(
        {
            "promptTokenCount": 66,
            "responseTokenCount": 74,
            "totalTokenCount": 131,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 57}, {"modality": "IMAGE", "tokenCount": 9}],
            "responseTokensDetails": [{"modality": "TEXT", "tokenCount": 74}],
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (66, 74, 131)
    assert usage.prompt_tokens_details.text_tokens == 57
    assert usage.prompt_tokens_details.image_tokens == 9
    assert usage.prompt_tokens_details.audio_tokens is None
    assert usage.prompt_tokens_details.cached_tokens is None
    assert usage.completion_tokens_details.text_tokens == 74


def test_vertex_ai_usage_metadata_with_image_tokens():
    usage = _usage(
        {
            "promptTokenCount": 14,
            "candidatesTokenCount": 1442,
            "totalTokenCount": 1614,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 14}],
            "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}, {"modality": "TEXT", "tokenCount": 322}],
            "thoughtsTokenCount": 158,
        }
    )
    ctd = usage.completion_tokens_details
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (14, 1600, 1614)
    assert (ctd.image_tokens, ctd.text_tokens, ctd.reasoning_tokens) == (1120, 322, 158)
    assert ctd.image_tokens + ctd.text_tokens + ctd.reasoning_tokens == usage.completion_tokens


def test_vertex_ai_usage_metadata_with_image_tokens_auto_calculated_text():
    usage = _usage(
        {
            "promptTokenCount": 14,
            "candidatesTokenCount": 1442,
            "totalTokenCount": 1614,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 14}],
            "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
            "thoughtsTokenCount": 158,
        }
    )
    ctd = usage.completion_tokens_details
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (14, 1600, 1614)
    assert (ctd.image_tokens, ctd.text_tokens, ctd.reasoning_tokens) == (1120, 1442 - 1120, 158)


def test_vertex_ai_usage_metadata_with_image_tokens_in_prompt():
    usage = _usage(
        {
            "promptTokenCount": 533,
            "candidatesTokenCount": 1337,
            "totalTokenCount": 1870,
            "promptTokensDetails": [{"modality": "IMAGE", "tokenCount": 527}, {"modality": "TEXT", "tokenCount": 6}],
            "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
            "thoughtsTokenCount": 217,
        }
    )
    ptd = usage.prompt_tokens_details
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (533, 1337, 1870)
    assert (ptd.text_tokens, ptd.image_tokens) == (6, 527)
    assert usage.completion_tokens_details.image_tokens == 1120
    assert usage.completion_tokens_details.reasoning_tokens == 217
    assert ptd.text_tokens + ptd.image_tokens == usage.prompt_tokens


def test_vertex_ai_usage_metadata_accumulates_duplicate_modalities():
    usage = _usage(
        {
            "promptTokenCount": 210,
            "cachedContentTokenCount": 54,
            "candidatesTokenCount": 50,
            "totalTokenCount": 260,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 20},
                {"modality": "IMAGE", "tokenCount": 90},
                {"modality": "IMAGE", "token_count": 100},
            ],
            "candidatesTokensDetails": [
                {"modality": "IMAGE", "tokenCount": 30},
                {"modality": "TEXT", "tokenCount": 15},
                {"modality": "TEXT", "token_count": 5},
            ],
            "cacheTokensDetails": [
                {"modality": "TEXT", "tokenCount": 4},
                {"modality": "IMAGE", "tokenCount": 40},
                {"modality": "IMAGE", "token_count": 10},
            ],
        }
    )
    ptd = usage.prompt_tokens_details
    assert (ptd.text_tokens, ptd.image_tokens, ptd.cached_tokens) == (20, 190, 54)
    details = ptd.cached_tokens_details
    assert (details if isinstance(details, dict) else details.model_dump(exclude_none=True)) == {
        "text_tokens": 4,
        "image_tokens": 50,
    }
    assert usage.completion_tokens_details.text_tokens == 20
    assert usage.completion_tokens_details.image_tokens == 30
    assert usage.completion_tokens == 50


# ---------------------------------------------------------------- request mapping helpers

USER = [{"role": "user", "content": "Hello, world!"}]


def _body(model, params, messages=USER):
    return gemini.chat_body(model, messages, params)


def _config(model, params):
    return _body(model, params).get("generationConfig", {})


def _tool_keys(body):
    return {key for tool in body.get("tools", []) for key in tool}


# ---------------------------------------------------------------- tools


def test_vertex_ai_map_tools():
    tools = _body("gemini-2.5-flash", {"tools": [{"code_execution": {}}]})["tools"]
    assert len(tools) == 1
    assert tools[0]["code_execution"] == {}
    new_tools = _body("gemini-2.5-flash", {"tools": [{"codeExecution": {}}]})["tools"]
    assert len(new_tools) == 1
    assert new_tools[0]["code_execution"] == {}
    assert tools == new_tools


def test_vertex_ai_map_tools_keeps_repeated_chat_tools_when_no_namespace_is_sent():
    function = {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}
    tools = _body("gemini-2.5-flash", {"tools": [{"type": "function", "function": function}] * 2})["tools"]
    assert [d["name"] for d in tools[0]["function_declarations"]] == ["get_weather", "get_weather"]


def test_vertex_ai_map_tool_with_anyof():
    def base_branch(extra):
        return [
            {
                "type": "function",
                "function": {
                    "name": "git_create_branch",
                    "description": "Creates a new branch from an optional base branch",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "repo_path": {"title": "Repo Path", "type": "string"},
                            "branch_name": {"title": "Branch Name", "type": "string"},
                            "base_branch": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, **extra},
                        },
                        "required": ["repo_path", "branch_name"],
                        "title": "GitCreateBranch",
                    },
                },
            }
        ]

    tools = _body("gemini-2.5-flash", {"tools": base_branch({"title": "Base Branch"})})["tools"]
    assert tools[0]["function_declarations"][0]["parameters"]["properties"]["base_branch"] == {
        "anyOf": [{"type": "string", "nullable": True, "title": "Base Branch"}]
    }
    tools = _body("gemini-2.5-flash", {"tools": base_branch({})})["tools"]
    assert tools[0]["function_declarations"][0]["parameters"]["properties"]["base_branch"] == {
        "anyOf": [{"type": "string", "nullable": True}]
    }


def test_vertex_ai_map_google_maps_tool_simple():
    body = _body("gemini-2.5-flash", {"tools": [{"googleMaps": {"enableWidget": "ENABLE_WIDGET"}}]})
    assert len(body["tools"]) == 1
    assert body["tools"][0]["googleMaps"]["enableWidget"] == "ENABLE_WIDGET"
    assert "toolConfig" not in body


def test_vertex_ai_map_google_maps_tool_with_location():
    body = _body(
        "gemini-2.5-flash",
        {
            "tools": [
                {
                    "googleMaps": {
                        "enableWidget": "ENABLE_WIDGET",
                        "latitude": 37.7749,
                        "longitude": -122.4194,
                        "languageCode": "en_US",
                    }
                }
            ]
        },
    )
    assert len(body["tools"]) == 1
    maps = body["tools"][0]["googleMaps"]
    assert maps == {"enableWidget": "ENABLE_WIDGET"}
    retrieval = body["toolConfig"]["retrievalConfig"]
    assert retrieval["latLng"] == {"latitude": 37.7749, "longitude": -122.4194}
    assert retrieval["languageCode"] == "en_US"


def test_vertex_ai_multiple_tool_types_separate_objects():
    tools = _body("gemini-2.5-flash", {"tools": [{"enterpriseWebSearch": {}}, {"url_context": {}}]})["tools"]
    assert len(tools) == 2
    assert [list(t) for t in tools] == [["enterpriseWebSearch"], ["url_context"]]


GET_WEATHER_FN = {"type": "function", "function": {"name": "get_weather", "description": "Get weather"}}
MY_FUNC = {"type": "function", "function": {"name": "my_func", "description": "A function"}}


def test_vertex_ai_function_declarations_with_other_tools_separate():
    tools = _body("gemini-2.5-flash", {"tools": [GET_WEATHER_FN, {"googleSearch": {}}, {"code_execution": {}}]})["tools"]
    assert len(tools) == 2
    assert {k for t in tools for k in t} == {"function_declarations", "code_execution"}
    assert tools[0]["function_declarations"][0]["name"] == "get_weather"


def test_vertex_ai_single_tool_type_still_works():
    tools = _body("gemini-2.5-flash", {"tools": [{"code_execution": {}}]})["tools"]
    assert tools == [{"code_execution": {}}]


def test_vertex_ai_mixed_search_and_function_tools_drops_search():
    tools = _body(
        "gemini-2.5-flash",
        {
            "tools": [
                {"enterpriseWebSearch": {}},
                {"urlContext": {}},
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                },
            ]
        },
    )["tools"]
    assert len(tools) == 1
    assert tools[0]["function_declarations"][0]["name"] == "get_weather"


def test_vertex_ai_mixed_google_search_and_function_tools_drops_search():
    tools = _body("gemini-2.5-flash", {"tools": [{"googleSearch": {}}, MY_FUNC]})["tools"]
    assert len(tools) == 1
    assert tools[0]["function_declarations"][0]["name"] == "my_func"


def test_vertex_ai_search_tools_only_no_drop():
    tools = _body("gemini-2.5-flash", {"tools": [{"enterpriseWebSearch": {}}, {"urlContext": {}}]})["tools"]
    assert len(tools) == 2
    assert {next(iter(t)) for t in tools} == {"enterpriseWebSearch", "url_context"}


def test_vertex_ai_function_tools_with_code_execution_preserved():
    tools = _body("gemini-2.5-flash", {"tools": [{"code_execution": {}}, MY_FUNC]})["tools"]
    assert len(tools) == 2
    assert {k for t in tools for k in t} == {"function_declarations", "code_execution"}


def test_vertex_ai_mixed_tools_and_web_search_options_drops_search():
    body = _body(
        "gemini-2.5-flash",
        {"tools": [{"type": "function", "function": {"name": "exec_command", "description": "Run a command"}}],
         "web_search_options": {}},
    )
    assert "function_declarations" in _tool_keys(body)
    assert "googleSearch" not in _tool_keys(body)


def test_vertex_ai_openai_web_search_tool_transformation():
    assert _body("gemini-2.5-flash", {"tools": [{"type": "web_search"}]})["tools"] == [{"googleSearch": {}}]


def test_vertex_ai_openai_web_search_preview_tool_transformation():
    assert _body("gemini-2.5-flash", {"tools": [{"type": "web_search_preview"}]})["tools"] == [{"googleSearch": {}}]


def test_vertex_ai_openai_web_search_with_function_tools():
    tools = _body("gemini-2.5-flash", {"tools": [{"type": "web_search"}, GET_WEATHER_FN]})["tools"]
    assert len(tools) == 1
    assert tools[0]["function_declarations"][0]["name"] == "get_weather"


def test_vertex_ai_multiple_function_declarations_grouped():
    tools = _body(
        "gemini-2.5-flash",
        {
            "tools": [
                {"type": "function", "function": {"name": "func1", "description": "First function"}},
                {"type": "function", "function": {"name": "func2", "description": "Second function"}},
            ]
        },
    )["tools"]
    assert len(tools) == 1
    assert [f["name"] for f in tools[0]["function_declarations"]] == ["func1", "func2"]


def test_vertex_ai_web_search_options_parameter():
    assert _body("gemini-2.5-flash", {"web_search_options": {}})["tools"] == [{"googleSearch": {}}]


def test_vertex_ai_web_search_options_in_map_openai_params():
    body = _body("gemini-2.5-flash", {"web_search_options": {}})
    assert len(body["tools"]) == 1
    assert body["tools"][0]["googleSearch"] == {}
    assert "web_search_options" not in body


def test_gemini_reasoning_effort_and_function_tool_share_request():
    body = _body(
        "gemini-2.5-flash",
        {
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}],
        },
    )
    assert body["generationConfig"]["thinkingConfig"] == {"includeThoughts": True, "thinkingBudget": 1024}
    assert body["tools"] == [{"function_declarations": [{"name": "lookup", "parameters": {"type": "object"}}]}]


# ---------------------------------------------------------------- tool schemas

LOOKUP_PROPERTIES = {"a": {"type": "string"}, "b": {"type": "string"}}
LOOKUP_BY_A = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
LOOKUP_BY_B = {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}
WEATHER_PARAMETERS = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
WEATHER_VERTEX_PARAMETERS = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
ROOT_ONE_OF = {"oneOf": [LOOKUP_BY_A, LOOKUP_BY_B]}


@pytest.mark.parametrize(
    "parameters",
    [
        {
            "type": "object",
            "properties": LOOKUP_PROPERTIES,
            "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
            "additionalProperties": False,
        },
        {"type": ["object", "null"], "properties": LOOKUP_PROPERTIES, "anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
        {"anyOf": [{**LOOKUP_BY_A, "additionalProperties": False}, LOOKUP_BY_B]},
        {
            "type": "object",
            "properties": {"limit": {"type": "integer"}},
            "anyOf": [
                {"properties": {"query": {"type": "string"}}, "required": ["query"]},
                {"properties": {"url": {"type": "string"}}, "required": ["url"]},
            ],
        },
        {"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"oneOf": [LOOKUP_BY_A, LOOKUP_BY_B]}}},
        {"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"$ref": "#/$defs/Union"}, "Union": {"anyOf": [LOOKUP_BY_A, LOOKUP_BY_B]}}},
        {"allOf": [{"type": "object", "properties": LOOKUP_PROPERTIES}, {"required": ["b"]}]},
    ],
    ids=[
        "object-with-required-branches",
        "nullable-object-with-required-branches",
        "root-object-branches",
        "object-with-property-branches",
        "root-ref-to-union",
        "chained-root-ref-to-union",
        "root-all-of",
    ],
)
def test_gemini_sends_a_union_root_tool_schema_unchanged_as_parameters_json_schema(wire, parameters):
    wire.reply(json=_ok_reply())
    literllm.completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Look up the record named Atlas"}],
        tools=[
            {"type": "function", "function": {"name": "lookup", "parameters": deepcopy(parameters)}},
            {"type": "function", "function": {"name": "weather", "parameters": deepcopy(WEATHER_PARAMETERS)}},
        ],
        api_key=KEY,
        api_base=_base(wire),
    )
    assert wire.requests[-1].json()["tools"] == [
        {
            "function_declarations": [
                {"name": "lookup", "parametersJsonSchema": parameters},
                {"name": "weather", "parameters": WEATHER_VERTEX_PARAMETERS},
            ]
        }
    ]


def test_vertex_sends_a_union_root_tool_schema_built_with_tuples_as_parameters_json_schema():
    body = _body(
        "gemini-2.5-flash",
        {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"anyOf": ({**LOOKUP_BY_A, "required": ("a",)}, LOOKUP_BY_B)}}}]},
    )
    assert body["tools"] == [
        {"function_declarations": [{"name": "lookup", "parametersJsonSchema": {"anyOf": [LOOKUP_BY_A, LOOKUP_BY_B]}}]}
    ]


@pytest.mark.parametrize(
    ("lookup_parameters", "tool_choice", "expected_field"),
    [
        (ROOT_ONE_OF, "required", "parameters"),
        (ROOT_ONE_OF, {"type": "function", "function": {"name": "lookup"}}, "parameters"),
        ({"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"anyOf": [LOOKUP_BY_A, LOOKUP_BY_B]}}}, "required", "parameters"),
        (
            {"type": "object", "properties": LOOKUP_PROPERTIES, "anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
            "required",
            "parametersJsonSchema",
        ),
        (ROOT_ONE_OF, {"type": "function", "function": {"name": "weather"}}, "parametersJsonSchema"),
        (ROOT_ONE_OF, "auto", "parametersJsonSchema"),
        ({"allOf": [{"type": "object", "properties": LOOKUP_PROPERTIES}, {"required": ["b"]}]}, "required", "parametersJsonSchema"),
    ],
    ids=[
        "required",
        "named-union-tool",
        "required-root-ref-to-union",
        "required-root-properties-beside-union",
        "named-other-tool",
        "auto",
        "required-root-all-of",
    ],
)
def test_vertex_keeps_a_union_root_tool_on_parameters_when_the_call_can_be_forced_to_it(
    lookup_parameters, tool_choice, expected_field
):
    tools = [
        {"type": "function", "function": {"name": "lookup", "parameters": deepcopy(lookup_parameters)}},
        {"type": "function", "function": {"name": "weather", "parameters": deepcopy(WEATHER_PARAMETERS)}},
    ]
    body = _body("gemini-2.5-flash", {"tool_choice": tool_choice, "tools": tools})
    lookup, weather = body["tools"][0]["function_declarations"]
    assert {f for f in ("parameters", "parametersJsonSchema") if f in lookup} == {expected_field}
    assert weather == {"name": "weather", "parameters": WEATHER_VERTEX_PARAMETERS}


@pytest.mark.parametrize(
    ("model", "kind_schema", "expected_kind"),
    [
        ("gemini-2.5-flash", {"const": "card"}, {"type": "string", "enum": ["card"]}),
        ("gemini-2.5-flash", {"const": "ledger-7", "type": "string"}, {"type": "string", "enum": ["ledger-7"]}),
        ("gemini-2.5-flash", {"const": "card", "enum": ["card", "bank"]}, {"type": "string", "enum": ["card"]}),
        ("gemini-4-argon", {"const": 7}, {"type": "integer", "enum": ["7"]}),
        ("gemini-2.5-flash", {"const": 7}, {"type": "integer"}),
        ("gemini-2.5-flash", {"const": 1.5}, {"type": "number"}),
        ("gemini-2.5-flash", {"const": True}, {"type": "boolean"}),
        ("gemini-2.5-flash", {"type": ["string", "null"], "const": "card"}, {"type": "string", "enum": ["card"]}),
        ("gemini-4-argon", {"type": "integer", "const": 7.0}, {"type": "integer", "enum": ["7"]}),
    ],
)
def test_vertex_sends_a_tool_parameter_const_as_its_type_and_the_one_enum_value_gemini_enforces(
    model, kind_schema, expected_kind
):
    body = _body(
        model,
        {"tools": [{"type": "function", "function": {"name": "pay", "parameters": {"type": "object", "properties": {"kind": kind_schema}}}}]},
    )
    assert body["tools"][0]["function_declarations"][0]["parameters"]["properties"]["kind"] == expected_kind


CARD_PAYMENT = {
    "type": "object",
    "properties": {"kind": {"const": "card"}, "number": {"type": "string"}},
    "required": ["kind", "number"],
}
BANK_PAYMENT = {
    "type": "object",
    "properties": {"kind": {"const": "bank"}, "iban": {"type": "string"}},
    "required": ["kind", "iban"],
}
PINNED_PAYMENTS = {
    "anyOf": [
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["card"]}, "number": {"type": "string"}},
            "required": ["kind", "number"],
        },
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["bank"]}, "iban": {"type": "string"}},
            "required": ["kind", "iban"],
        },
    ]
}


@pytest.mark.parametrize(
    ("parameters", "tool_choice", "expected_declaration"),
    [
        ({"anyOf": [CARD_PAYMENT, BANK_PAYMENT]}, "auto", {"name": "pay", "parametersJsonSchema": PINNED_PAYMENTS}),
        (
            {"anyOf": [CARD_PAYMENT, BANK_PAYMENT]},
            {"type": "function", "function": {"name": "pay"}},
            {"name": "pay", "parameters": PINNED_PAYMENTS},
        ),
        ({"$ref": "#/$defs/Card", "$defs": {"Card": CARD_PAYMENT}}, "auto", {"name": "pay", "parameters": PINNED_PAYMENTS["anyOf"][0]}),
    ],
    ids=["union-root-auto", "union-root-forced", "root-ref-to-object"],
)
def test_vertex_pins_tool_consts_on_whichever_schema_field_the_tool_goes_on(parameters, tool_choice, expected_declaration):
    body = _body(
        "gemini-2.5-flash",
        {"tool_choice": tool_choice, "tools": [{"type": "function", "function": {"name": "pay", "parameters": deepcopy(parameters)}}]},
    )
    assert body["tools"][0]["function_declarations"] == [expected_declaration]


def test_vertex_response_json_schema_pins_a_const_inside_the_defs_it_keeps():
    config = _schema(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "payment",
                "schema": {
                    "type": "object",
                    "properties": {"payment": {"$ref": "#/$defs/Card"}},
                    "required": ["payment"],
                    "$defs": {"Card": {"type": "object", "properties": {"kind": {"const": "card", "type": "string"}}}},
                },
            },
        },
        "gemini-4-argon",
    )
    assert config["response_json_schema"] == {
        "type": "object",
        "properties": {"payment": {"$ref": "#/$defs/Card"}},
        "required": ["payment"],
        "$defs": {"Card": {"type": "object", "properties": {"kind": {"type": "string", "enum": ["card"]}}}},
    }


@pytest.mark.parametrize(
    ("model", "expected_level"),
    [("gemini-3.8-flash", {"type": "integer", "enum": ["1", "2", "5"]}), ("gemini-2.5-flash", {"type": "integer"})],
)
def test_gemini_tool_mapping_sends_integer_enums_to_gemini_3_and_keeps_caller_tools(model, expected_level):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_priority",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}},
                    "required": ["level"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    caller_tools = deepcopy(tools)
    body = _body(model, {"tools": tools})
    assert body["tools"][0]["function_declarations"][0]["parameters"]["properties"]["level"] == expected_level
    assert tools == caller_tools


@pytest.mark.parametrize(
    ("model", "expected_level"),
    [("gemini-flash-latest", {"type": "integer", "enum": ["1", "2", "5"]}), ("gemini-1.5-pro", {"type": "integer"})],
)
def test_gemini_response_schema_sends_integer_enums_to_gemini_3(model, expected_level):
    config = _schema(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "task",
                "schema": {"type": "object", "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}}, "required": ["level"]},
            },
        },
        model,
    )
    assert config["response_schema"]["properties"]["level"] == expected_level


# ---------------------------------------------------------------- reasoning_effort and sampling


def test_is_gemini_3_or_newer():
    yes = [
        "gemini-3-pro-preview", "gemini-3-flash", "gemini-3-pro", "gemini-3.1-pro-preview", "gemini-test-id-bla",
        "test-id-bla", "gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest",
        "vertex_ai/gemini-3-pro-preview", "gemini/gemini-3-pro-preview",
    ]
    no = [
        "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-pro", "gemini-pro", "gemini-flash",
        "4965075652664360960", "gemini/4965075652664360960", "gemini/ft-uuid", "gemma-3-27b-it",
        "gemini/gemma-3-27b-it", "",
    ]
    assert [m for m in yes if not gemini.is_gemini_3_or_newer(m)] == []
    assert [m for m in no if gemini.is_gemini_3_or_newer(m)] == []


@pytest.mark.parametrize("model", ["gemini-3.1-pro-preview", "gemini-3-flash", "gemini-test-id-bla", "test-id-bla"])
def test_gemini_3_reasoning_effort_maps_to_thinking_level(model):
    assert "reasoning_effort" in gemini.supported_params(model)
    for effort in ("low", "medium", "high"):
        config = _config(model, {"reasoning_effort": effort})
        assert config["thinkingConfig"] == {"thinkingLevel": effort, "includeThoughts": True}
        assert "temperature" not in config


@pytest.mark.parametrize("model", ["4965075652664360960", "gemini/4965075652664360960", "gemini/ft-uuid", "gemma-3-27b-it"])
def test_fine_tuned_endpoint_and_gemma_get_no_gemini_3_default_temperature(model):
    config = _config(model, {"max_tokens": 10})
    assert config["max_output_tokens"] == 10
    assert "temperature" not in config


def test_reasoning_effort_maps_to_thinking_level_gemini_3():
    expected = {
        "minimal": ("low", True), "low": ("low", True), "medium": ("medium", True), "high": ("high", True),
        "disable": ("low", False), "none": ("low", False),
    }
    for effort, (level, include) in expected.items():
        thinking = _config("gemini-3-pro-preview", {"reasoning_effort": effort})["thinkingConfig"]
        assert (thinking["thinkingLevel"], thinking["includeThoughts"]) == (level, include)


@pytest.mark.parametrize("model", ["gemini-3.7-flash", "gemini/gemini-3.8-flash"])
@pytest.mark.parametrize(("reasoning_effort", "include_thoughts"), [("minimal", True), ("none", False), ("disable", False)])
def test_gemini_37_38_flash_floor_minimal_thinking_level(model, reasoning_effort, include_thoughts):
    thinking = gemini._thinking_config(reasoning_effort, model)
    assert thinking["thinkingLevel"] == "low"
    assert thinking["includeThoughts"] is include_thoughts


@pytest.mark.parametrize(
    ("model", "reasoning_effort", "expected_level", "include_thoughts"),
    [
        ("gemini-3-flash-preview", "minimal", "minimal", True),
        ("gemini-3-flash-preview", "none", "minimal", False),
        ("gemini-3-flash-preview", "disable", "minimal", False),
        ("gemini-3.6-flash", "minimal", "minimal", True),
        ("gemini-3.6-flash", "none", "minimal", False),
        ("gemini-3.6-flash", "disable", "minimal", False),
        ("gemini-3.5-flash", "minimal", "minimal", True),
        ("gemini-3.5-flash", "none", "minimal", False),
        ("gemini-3.5-flash", "disable", "minimal", False),
        ("gemini-3.8-flash", "medium", "medium", True),
    ],
)
def test_gemini_flash_minimal_thinking_support(model, reasoning_effort, expected_level, include_thoughts):
    thinking = gemini._thinking_config(reasoning_effort, model)
    assert (thinking["thinkingLevel"], thinking["includeThoughts"]) == (expected_level, include_thoughts)


def test_gemini_38_flash_public_reasoning_effort_none_uses_low():
    assert _config("gemini-3.8-flash", {"reasoning_effort": "none"})["thinkingConfig"] == {
        "thinkingLevel": "low",
        "includeThoughts": False,
    }


def test_reasoning_effort_dict_format_gemini_3():
    for effort in ("high", "low", "medium"):
        value = {"effort": effort, "summary": "auto"} if effort == "high" else {"effort": effort}
        thinking = _config("gemini-3-pro-preview", {"reasoning_effort": value})["thinkingConfig"]
        assert (thinking["thinkingLevel"], thinking["includeThoughts"]) == (effort, True)
    assert "thinkingConfig" not in _config("gemini-3-pro-preview", {"reasoning_effort": {"summary": "auto"}})


@pytest.mark.parametrize("model", ["gemini-3-pro-preview", "gemini-flash-latest"])
def test_gemini_3_omits_temperature_when_not_specified(model):
    assert "temperature" not in _config(model, {})


def test_gemini_3_explicit_temperature_is_still_forwarded():
    assert _config("gemini-3-pro-preview", {"temperature": 0.4})["temperature"] == 0.4


def test_get_optional_params_gemini_3_has_no_default_temperature():
    config = _config("gemini-3-pro-preview", {"reasoning_effort": "medium"})
    assert "temperature" not in config
    assert config["thinkingConfig"]["thinkingLevel"] == "medium"


def test_gemini_supported_openai_params_omit_sampling_params_when_flagged_off(monkeypatch):
    monkeypatch.setitem(literllm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})
    supported = set(gemini.supported_params("gemini-zeta-9"))
    assert not supported & {"temperature", "top_p", "top_k"}
    assert "max_tokens" in supported


@pytest.mark.parametrize("reasoning_effort", ["minimal", "none"])
@pytest.mark.parametrize(
    ("model_key", "model", "row", "expected_level"),
    [("gemini/gemini-zeta-9-image", "gemini-zeta-9-image", {"supports_minimal_reasoning_effort": True}, "minimal")],
    ids=["studio_flag_on_non_flash"],
)
def test_minimal_thinking_level_follows_the_model_map_flag_before_the_flash_name_rule(
    model_key, model, row, expected_level, reasoning_effort, monkeypatch
):
    monkeypatch.setitem(literllm.model_cost, model_key, {"litellm_provider": "gemini", **row})
    assert gemini._thinking_config(reasoning_effort, model)["thinkingLevel"] == expected_level


def test_minimal_thinking_check_stays_quiet_for_an_unmapped_non_flash_model():
    assert gemini._thinking_config("minimal", "gemini-zeta-unmapped-image")["thinkingLevel"] == "low"


def test_gemini_3_image_models_no_thinking_config():
    config = _config("gemini-3-pro-image-preview", {})
    assert "thinkingConfig" not in config
    assert "temperature" not in config


def test_gemini_3_text_models_get_thinking_config():
    config = _config("gemini-3-pro-preview", {})
    assert "thinkingConfig" not in config
    assert "temperature" not in config


def test_gemini_image_models_excluded_from_thinking():
    for model in ["gemini-3-pro-image-preview", "gemini-3-pro-image-generation", "gemini-3-flash-image-preview", "gemini/gemini-3-image-edit"]:
        assert "thinkingConfig" not in _config(model, {})


@pytest.mark.parametrize("model", ["gemini-2.5-flash"])
@pytest.mark.parametrize("reasoning_effort", ["banana", "xhigh"])
def test_invalid_reasoning_effort_is_a_400_not_a_500(model, reasoning_effort):
    with pytest.raises(literllm.BadRequestError) as exc_info:
        _body(model, {"reasoning_effort": reasoning_effort})
    assert exc_info.value.status_code == 400
    message = str(exc_info.value)
    assert reasoning_effort in message
    for supported in ("minimal", "low", "medium", "high", "none", "disable"):
        assert supported in message


def test_invalid_reasoning_effort_surfaces_as_400_through_completion(wire):
    with pytest.raises(literllm.BadRequestError) as exc_info:
        literllm.completion(
            model="gemini/gemini-3-pro-preview",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="banana",
            api_key=KEY,
            api_base=_base(wire),
        )
    assert exc_info.value.status_code == 400
    assert not isinstance(exc_info.value, literllm.APIConnectionError)
    assert wire.requests == []


@pytest.mark.parametrize("model", ["gemini-4-hydrogen", "gemini/gemini-4-hydrogen"])
def test_xhigh_reasoning_effort_maps_to_the_xhigh_thinking_level_for_a_model_that_supports_it(model, monkeypatch):
    if "gemini/gemini-4-hydrogen" not in literllm.model_cost:
        monkeypatch.setitem(
            literllm.model_cost,
            "gemini/gemini-4-hydrogen",
            {"litellm_provider": "gemini", "supports_xhigh_reasoning_effort": True, "supports_reasoning": True},
        )
    assert _config(model, {"reasoning_effort": "xhigh"})["thinkingConfig"] == {"thinkingLevel": "xhigh", "includeThoughts": True}


@pytest.mark.parametrize("model", ["gemini-4-argon", "gemini-3.8-flash", "gemini-3-pro-preview"])
def test_xhigh_reasoning_effort_is_a_400_for_a_gemini_model_that_does_not_support_it(model):
    with pytest.raises(literllm.BadRequestError) as exc_info:
        _body(model, {"reasoning_effort": "xhigh"})
    assert exc_info.value.status_code == 400
    assert "xhigh" in str(exc_info.value)


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-3-pro-preview"])
def test_supported_reasoning_efforts_still_map(model):
    for effort in gemini.SUPPORTED_REASONING_EFFORTS:
        assert "thinkingConfig" in _config(model, {"reasoning_effort": effort})


def test_gemini_reasoning_effort_minimal():
    for model, budget in [("gemini-2.5-flash", 1), ("gemini-2.5-pro", 128), ("gemini-2.5-flash-lite", 512)]:
        thinking = _config(model, {"reasoning_effort": "minimal"})["thinkingConfig"]
        assert thinking["thinkingBudget"] == budget
        assert thinking.get("includeThoughts", True)


def test_reasoning_effort_none_mapping():
    thinking = gemini._thinking_config("none", "gemini-2.0-flash-thinking-exp-01-21")
    assert thinking["thinkingBudget"] == 0
    assert thinking["includeThoughts"] is False


def test_gemini_31_flash_lite_reasoning_effort_minimal():
    thinking = _config("gemini-3.1-flash-lite-preview", {"reasoning_effort": "minimal"})["thinkingConfig"]
    assert thinking["thinkingLevel"] == "minimal"
    assert thinking["includeThoughts"] is True
    assert "thinkingBudget" not in thinking


# ---------------------------------------------------------------- service_tier


def test_vertex_ai_service_tier_in_map_openai_params():
    assert _body("gemini-3-pro-preview", {"service_tier": "FLEX"})["serviceTier"] == "flex"
    assert _body("gemini-3-pro-preview", {"service_tier": "SERVICE_TIER_PRIORITY"})["serviceTier"] == "priority"


@pytest.mark.parametrize("service_tier", ["turbo", "scale"])
def test_vertex_ai_unknown_service_tier_answers_400(service_tier):
    with pytest.raises(literllm.UnsupportedParamsError, match=f"Invalid `service_tier`: '{service_tier}'") as raised:
        _body("gemini-2.5-flash", {"service_tier": service_tier})
    assert "'standard_only'" in str(raised.value)


def test_service_tier_reaches_vertex_as_headers_and_ai_studio_as_body(wire):
    wire.reply(json=_ok_reply())
    literllm.completion(
        model="gemini/gemini-2.5-flash", messages=USER, service_tier="flex", api_key=KEY, api_base=_base(wire)
    )
    sent = wire.requests[-1]
    assert sent.json()["serviceTier"] == "flex"
    assert not any("service-tier" in h or "request-type" in h for h in sent.headers)


# ---------------------------------------------------------------- more usage


def test_vertex_ai_usage_metadata_missing_token_count():
    usage = _usage(
        {
            "promptTokenCount": 57,
            "responseTokenCount": 74,
            "totalTokenCount": 131,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 57}],
            "responseTokensDetails": [{"modality": "TEXT"}, {"modality": "AUDIO"}],
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (57, 74, 131)
    assert usage.completion_tokens_details.text_tokens == 0
    assert usage.completion_tokens_details.audio_tokens == 0


def test_gemini_3_flash_preview_token_usage_fallback():
    usage = _usage({"promptTokenCount": 2145, "candidatesTokenCount": 509, "totalTokenCount": 2654})
    assert (usage.completion_tokens, usage.prompt_tokens, usage.total_tokens) == (509, 2145, 2654)
    assert usage.completion_tokens_details.text_tokens == 509
    assert usage.completion_tokens_details.image_tokens is None
    assert usage.completion_tokens_details.audio_tokens is None


def test_gemini_no_reasoning_fallback():
    usage = _usage({"promptTokenCount": 100, "candidatesTokenCount": 264, "totalTokenCount": 364})
    assert usage.completion_tokens == 264
    assert usage.completion_tokens_details.text_tokens == 264
    assert usage.completion_tokens_details.reasoning_tokens in (None, 0)


def test_gemini_token_usage_standard_response():
    usage = _usage(
        {
            "promptTokenCount": 100,
            "candidatesTokenCount": 50,
            "totalTokenCount": 150,
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 40}, {"modality": "IMAGE", "tokenCount": 10}],
        }
    )
    assert usage.completion_tokens == 50
    assert usage.completion_tokens_details.text_tokens == 40
    assert usage.completion_tokens_details.image_tokens == 10


def test_gemini_image_gen_usage_metadata_prompt_vs_completion_separation():
    usage = _usage(
        {
            "promptTokenCount": 101,
            "candidatesTokenCount": 1290,
            "totalTokenCount": 1391,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 101}],
            "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1290}],
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (101, 1290, 1391)
    assert usage.prompt_tokens_details.text_tokens == 101
    assert usage.prompt_tokens_details.image_tokens is None
    assert usage.prompt_tokens_details.audio_tokens is None
    assert usage.completion_tokens_details.image_tokens == 1290
    assert usage.completion_tokens_details.text_tokens == 0


def test_vertex_ai_usage_metadata_with_video_tokens_in_prompt():
    usage = _usage(
        {
            "promptTokenCount": 10449,
            "candidatesTokenCount": 79,
            "totalTokenCount": 10528,
            "trafficType": "ON_DEMAND",
            "promptTokensDetails": [
                {"modality": "VIDEO", "tokenCount": 10240},
                {"modality": "TEXT", "tokenCount": 9},
                {"modality": "AUDIO", "tokenCount": 200},
            ],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 79}],
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10449, 79, 10528)
    ptd = usage.prompt_tokens_details
    assert (ptd.video_tokens, ptd.text_tokens, ptd.audio_tokens) == (10240, 9, 200)
    assert usage.completion_tokens_details.text_tokens == 79
    assert getattr(usage.completion_tokens_details, "video_tokens", None) is None


def test_vertex_ai_usage_metadata_with_video_tokens_in_candidates():
    usage = _usage(
        {
            "promptTokenCount": 10,
            "candidatesTokenCount": 10330,
            "totalTokenCount": 10340,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
            "candidatesTokensDetails": [{"modality": "VIDEO", "tokenCount": 10240}, {"modality": "TEXT", "tokenCount": 90}],
        }
    )
    assert usage.completion_tokens == 10330
    assert usage.completion_tokens_details.video_tokens == 10240
    assert usage.completion_tokens_details.text_tokens == 90
    assert getattr(usage.prompt_tokens_details, "video_tokens", None) is None


def test_vertex_ai_usage_metadata_video_tokens_auto_calculated_text():
    usage = _usage(
        {
            "promptTokenCount": 10,
            "candidatesTokenCount": 10330,
            "totalTokenCount": 10340,
            "candidatesTokensDetails": [{"modality": "VIDEO", "tokenCount": 10240}],
        }
    )
    assert usage.completion_tokens_details.video_tokens == 10240
    assert usage.completion_tokens_details.text_tokens == 90


def test_vertex_ai_usage_metadata_video_tokens_with_caching():
    usage = _usage(
        {
            "promptTokenCount": 10449,
            "candidatesTokenCount": 79,
            "totalTokenCount": 10528,
            "cachedContentTokenCount": 5120,
            "promptTokensDetails": [
                {"modality": "VIDEO", "tokenCount": 10240},
                {"modality": "TEXT", "tokenCount": 9},
                {"modality": "AUDIO", "tokenCount": 200},
            ],
            "cacheTokensDetails": [{"modality": "VIDEO", "tokenCount": 5120}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 79}],
        }
    )
    ptd = usage.prompt_tokens_details
    assert (ptd.video_tokens, ptd.text_tokens, ptd.audio_tokens) == (5120, 9, 200)


DOCUMENT_USAGE = {
    "promptTokenCount": 782,
    "candidatesTokenCount": 4,
    "totalTokenCount": 878,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 8}, {"modality": "DOCUMENT", "tokenCount": 774}],
    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 4}],
    "thoughtsTokenCount": 92,
}


def test_vertex_ai_usage_metadata_with_document_tokens_in_prompt():
    usage = _usage(DOCUMENT_USAGE)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (782, 96, 878)
    assert usage.prompt_tokens_details.text_tokens == 782
    assert usage.completion_tokens_details.text_tokens == 4
    assert usage.completion_tokens_details.reasoning_tokens == 92


def test_vertex_ai_usage_metadata_with_document_tokens_cached():
    usage = _usage(
        {**DOCUMENT_USAGE, "cachedContentTokenCount": 400, "cacheTokensDetails": [{"modality": "DOCUMENT", "tokenCount": 400}]}
    )
    assert usage.prompt_tokens_details.text_tokens == 782
    assert usage.prompt_tokens_details.cached_tokens == 400
    details = usage.prompt_tokens_details.cached_tokens_details
    assert (details["text_tokens"] if isinstance(details, dict) else details.text_tokens) == 400
    # litellm prices this with a custom model_info; the rates here are gemini-2.5-flash's own.
    entry = literllm.model_cost["gemini/gemini-2.5-flash"]
    prompt_cost, _ = literllm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == pytest.approx(382 * entry["input_cost_per_token"] + 400 * entry["cache_read_input_token_cost"])


def test_calculate_web_search_requests_counts_unique_queries():
    one = [{"webSearchQueries": ["euro 2024 winner", "euro 2024 winner", "spain england final", ""]}]
    assert gemini.grounding_requests(one)[0] == 2
    across = [{"webSearchQueries": ["euro 2024 winner"]}, {"webSearchQueries": ["euro 2024 winner", "spain england final"]}]
    assert gemini.grounding_requests(across)[0] == 2
    assert gemini.grounding_requests([])[0] is None
    assert gemini.grounding_requests([{"webSearchQueries": ["", ""]}])[0] is None


# ---------------------------------------------------------------- grounding in streams


def _stream_usage(events, model="gemini-2.5-flash"):
    return _hidden_usage(_stream(model, events))


def test_vertex_ai_streaming_usage_web_search_calculation():
    usage = _stream_usage(
        [
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hello"}]},
                        "groundingMetadata": [{"webSearchQueries": ["", "What is the capital of France?", "Capital of France"]}],
                    }
                ],
                "usageMetadata": {"promptTokenCount": 57, "candidatesTokenCount": 10, "totalTokenCount": 67},
            }
        ]
    )
    assert usage.prompt_tokens_details.web_search_requests == 2


def test_vertex_ai_maps_grounding_chunk_parser_sets_maps_requests():
    usage = _stream_usage(
        [
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Here"}]},
                        "groundingMetadata": {**MAPS_CANDIDATE["groundingMetadata"], "groundingSupports": []},
                    }
                ],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 10, "totalTokenCount": 25},
            }
        ]
    )
    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
    assert not hasattr(usage.prompt_tokens_details, "web_search_requests")


def test_gemini_api_maps_grounding_chunk_parser_counts_queries_as_maps_requests():
    usage = _stream_usage(
        [
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Here"}]},
                        "groundingMetadata": [
                            {
                                "webSearchQueries": ["coffee shops near the Louvre"],
                                "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}],
                            }
                        ],
                    }
                ],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 10, "totalTokenCount": 25},
            }
        ]
    )
    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
    assert not hasattr(usage.prompt_tokens_details, "web_search_requests")


# ---------------------------------------------------------------- tool call parsing


def _tool_calls_of(parts, model="gemini-2.5-flash"):
    return _response({"candidates": [{"content": {"parts": parts}}], "usageMetadata": {}}, model).choices[0].message.tool_calls


def test_vertex_ai_transform_parts():
    calls = _tool_calls_of(
        [
            {"functionCall": {"name": "get_current_weather", "args": {"location": "Boston"}}},
            {"functionCall": {"name": "get_forecast", "args": {"location": "New York", "days": 3}}},
            {"text": "Some text content"},
        ]
    )
    assert len(calls) == 2
    assert (calls[0].function.name, calls[0].index) == ("get_current_weather", 0)
    assert (calls[1].function.name, calls[1].index) == ("get_forecast", 1)
    assert calls[1].function.arguments == '{"location": "New York", "days": 3}'
    # Cumulative indices across candidates.
    response = _response(
        {
            "candidates": [
                {"content": {"parts": [
                    {"functionCall": {"name": "get_weather", "args": {"location": "Boston"}}},
                    {"functionCall": {"name": "get_time", "args": {"timezone": "EST"}}},
                ]}, "index": 0},
                {"content": {"parts": [{"functionCall": {"name": "send_email", "args": {"to": "user@example.com"}}}]}, "index": 1},
            ],
            "usageMetadata": {},
        }
    )
    assert [c.index for c in response.choices[0].message.tool_calls] == [0, 1]
    assert [c.index for c in response.choices[1].message.tool_calls] == [2]
    assert getattr(_response({"candidates": [{"content": {"parts": [{"text": "Just text"}]}}], "usageMetadata": {}}).choices[0].message, "tool_calls", None) is None
    empty = _tool_calls_of([{"functionCall": {"name": "simple_function", "args": {}}}])
    assert empty[0].function.arguments == "{}"
    mixed = _tool_calls_of(
        [
            {"text": "Before function call"},
            {"functionCall": {"name": "function_a", "args": {"param": "value_a"}}},
            {"text": "Between function calls"},
            {"functionCall": {"name": "function_b", "args": {"param": "value_b"}}},
        ]
    )
    assert mixed[0].id != mixed[1].id
    assert mixed[0].id.startswith("call_") and mixed[1].id.startswith("call_")


def test_vertex_ai_tool_call_id_format():
    import re

    calls = _tool_calls_of(
        [
            {"functionCall": {"name": "get_weather", "args": {"location": "San Francisco", "unit": "celsius"}}},
            {"functionCall": {"name": "get_time", "args": {"timezone": "PST"}}},
        ]
    )
    for call in calls:
        assert re.fullmatch(r"call_[0-9a-f]{28}", call.id)
    assert calls[0].id != calls[1].id
    ids = {_tool_calls_of([{"functionCall": {"name": "test", "args": {}}}])[0].id for _ in range(10)}
    assert len(ids) == 10


def test_gemini_function_args_preserve_unicode():
    args = _tool_calls_of([{"functionCall": {"name": "send_message", "args": {"message": "やあ", "recipient": "たけし"}}}])[0].function.arguments
    assert json.loads(args) == {"message": "やあ", "recipient": "たけし"}
    assert "\\u" not in args and "やあ" in args and "たけし" in args
    args = _tool_calls_of([{"functionCall": {"name": "send_message", "args": {"message": "¡Hola! ¿Cómo estás?", "recipient": "José"}}}])[0].function.arguments
    assert json.loads(args) == {"message": "¡Hola! ¿Cómo estás?", "recipient": "José"}
    assert "\\u" not in args and "José" in args


# ---------------------------------------------------------------- thinking blocks and signatures


def _message(parts):
    return _response({"candidates": [{"content": {"parts": parts}}], "usageMetadata": {}}).choices[0].message


def test_thought_true_creates_thinking_block():
    blocks = _message([{"text": "Some thinking", "thought": True, "thoughtSignature": "sig-1"}]).thinking_blocks
    assert len(blocks) == 1
    assert (blocks[0]["thinking"], blocks[0]["signature"]) == ("Some thinking", "sig-1")


def test_thought_true_with_empty_text_creates_block():
    blocks = _message([{"text": "", "thought": True, "thoughtSignature": "sig-2"}]).thinking_blocks
    assert len(blocks) == 1
    assert blocks[0]["thinking"] == ""


def test_thought_signature_without_thought_does_not_create_block():
    assert not getattr(_message([{"text": "Some text", "thoughtSignature": "sig-3"}]), "thinking_blocks", None)


def test_extract_thought_signatures_from_regular_parts():
    message = _message([{"text": "I am Gemini", "thoughtSignature": "sig-regular-123"}])
    assert not getattr(message, "thinking_blocks", None)
    assert message.provider_specific_fields["thought_signatures"] == ["sig-regular-123"]


def test_extract_multiple_thought_signatures():
    message = _message(
        [{"text": "Part 1", "thoughtSignature": "sig-1"}, {"text": "Part 2", "thoughtSignature": "sig-2"}, {"text": "Part 3"}]
    )
    assert message.provider_specific_fields["thought_signatures"] == ["sig-1", "sig-2"]


def _model_turn(contents):
    return next(c for c in contents if c.get("role") == "model")


def test_round_trip_thought_signature_in_conversation():
    contents = gemini.convert_messages(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there", "provider_specific_fields": {"thought_signatures": ["sig-round-trip-abc"]}},
            {"role": "user", "content": "How are you?"},
        ],
        "gemini-2.5-flash",
    )
    part = _model_turn(contents)["parts"][0]
    assert part["text"] == "Hi there"
    assert part["thoughtSignature"] == "sig-round-trip-abc"


def test_round_trip_without_thought_signature_still_works():
    contents = gemini.convert_messages(
        [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}, {"role": "user", "content": "How are you?"}],
        "gemini-2.5-flash",
    )
    part = _model_turn(contents)["parts"][0]
    assert part["text"] == "Hi there"
    assert "thoughtSignature" not in part


# ---------------------------------------------------------------- messages


def _tool_call_messages(tool_call_id):
    return [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": tool_call_id, "type": "function", "function": {"name": "read", "arguments": '{"filePath": "/tmp"}'}}],
        },
        {"role": "tool", "tool_call_id": tool_call_id, "content": "ok"},
    ]


def _function_call_ids(contents):
    calls, responses = [], []
    for content in contents:
        for part in content.get("parts", []):
            fc = part.get("function_call") or part.get("functionCall")
            if fc is not None:
                calls.append(fc.get("id"))
            fr = part.get("function_response") or part.get("functionResponse")
            if fr is not None:
                responses.append(fr.get("id"))
    return calls, responses


def test_forward_gemini_function_call_id_is_gated_on_model_version_only():
    tid = "call_50e7e0fe0989464a89f188eda443"
    assert _function_call_ids(gemini.convert_messages(_tool_call_messages(tid), "gemini-3.5-flash")) == ([tid], [tid])
    assert _function_call_ids(gemini.convert_messages(_tool_call_messages(tid), "gemini-3-pro")) == ([tid], [tid])
    assert _function_call_ids(gemini.convert_messages(_tool_call_messages(tid), "gemini-2.5-flash")) == ([None], [None])
    assert _function_call_ids(gemini.convert_messages(_tool_call_messages(tid), "gemini-2.0-flash")) == ([None], [None])


def test_gemini_35_tool_calls_include_function_call_id():
    tid = "call_50e7e0fe0989464a89f188eda443"
    assert _function_call_ids(gemini.convert_messages(_tool_call_messages(tid), "gemini-3.5-flash")) == ([tid], [tid])


def test_gemini_25_tool_calls_omit_function_call_id():
    contents = gemini.convert_messages(_tool_call_messages("call_50e7e0fe0989464a89f188eda443"), "gemini-2.5-flash")
    for content in contents:
        for part in content.get("parts", []):
            for key in ("function_call", "functionCall", "function_response", "functionResponse"):
                if key in part:
                    assert "id" not in part[key]


def test_vertex_ai_forwarded_function_call_id_strips_thought_signature_suffix():
    bare = "call_50e7e0fe0989464a89f188eda443"
    contents = gemini.convert_messages(_tool_call_messages(f"{bare}{gemini.THOUGHT_SIGNATURE_SEPARATOR}sig123"), "gemini-3.5-flash")
    assert _function_call_ids(contents)[1] == [bare]


@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-2.5-flash"])
def test_tool_response_without_matching_tool_call_is_rejected(model):
    messages = _tool_call_messages("call_50e7e0fe0989464a89f188eda443")
    messages[-1] = {"role": "tool", "content": "ok"}
    with pytest.raises(Exception, match="Missing corresponding tool call"):
        gemini.convert_messages(messages, model)


def test_tool_call_no_arguments():
    contents = gemini.convert_messages(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_2c384bc6-de46-4f29-8adc-60dd5805d305", "function": {"name": "Get-FAQ", "arguments": "{}"}, "type": "function"}],
            },
        ],
        "gemini-2.5-flash",
    )
    calls = [p.get("function_call") or p.get("functionCall") for p in _model_turn(contents)["parts"]]
    assert [c for c in calls if c] == [{"name": "Get-FAQ", "args": {}}]


def test_tool_name_conversion():
    contents = gemini.convert_messages(
        [
            {"role": "user", "content": "Hello, what is your name and can you tell me the weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_123", "type": "function", "index": 0, "function": {"name": "get_weather", "arguments": '{"location":"San Francisco, CA"}'}}],
            },
            {"role": "tool", "tool_call_id": "call_123", "content": "27 degrees celsius and clear in San Francisco, CA"},
        ],
        "gemini-2.5-flash",
    )
    part = contents[-1]["parts"][0]
    assert (part.get("function_response") or part.get("functionResponse"))["name"] == "get_weather"


def test_prompt_factory_nested():
    contents = gemini.convert_messages(
        [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hi! 👋 \n\nHow can I help you today? 😊 \n"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi 2nd time"}]},
        ],
        "gemini-2.5-flash",
    )
    for content in contents:
        assert len(content["parts"]) == 1
        assert isinstance(content["parts"][0]["text"], str)


# ---------------------------------------------------------------- finish reasons, filters, model version


def _gen_body():
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12},
    }


def test_generate_content_transform_uses_reported_model_version():
    assert _response({**_gen_body(), "modelVersion": "gemini-x-served"}, "gemini-x").model == "gemini-x-served"


def test_generate_content_transform_falls_back_to_requested_model():
    assert _response(_gen_body(), "gemini-x").model == "gemini-x"


def test_streaming_chunk_carries_model_version():
    assert _stream("gemini-x", [{**_gen_body(), "modelVersion": "gemini-x-served"}])[0].model == "gemini-x-served"


def test_generate_content_transform_strips_version_suffix_from_model_version():
    assert _response({**_gen_body(), "modelVersion": "gemini-3.8-flash-001@default"}, "gemini-3.8-flash").model == "gemini-3.8-flash-001"


def test_prompt_blocked_chunk_keeps_served_model_version():
    chunks = _stream(
        "gemini-3.8-flash",
        [{"promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "prompt was blocked"}, "modelVersion": "gemini-3.8-flash-001", "responseId": "resp-1"}],
    )
    assert chunks[0].model == "gemini-3.8-flash-001"
    assert chunks[0].choices[0].finish_reason == "content_filter"


def test_chunk_parser_handles_prompt_feedback_block():
    chunks = _stream(
        "gemini-3-pro-preview",
        [{"promptFeedback": {"blockReason": "PROHIBITED_CONTENT", "blockReasonMessage": "The prompt is blocked due to prohibited contents"},
          "responseId": "test_response_id", "modelVersion": "gemini-3-pro-preview"}],
    )
    assert len(chunks[0].choices) == 1
    assert chunks[0].choices[0].finish_reason == "content_filter"
    assert chunks[0].choices[0].delta.content is None


def test_chunk_parser_handles_prompt_feedback_safety_block():
    chunks = _stream(
        "gemini-3-pro-preview",
        [{"promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "The prompt is blocked due to safety concerns"}, "responseId": "x"}],
    )
    assert len(chunks[0].choices) == 1
    assert chunks[0].choices[0].finish_reason == "content_filter"


def test_chunk_parser_handles_prompt_feedback_block_with_usage():
    chunks = _stream(
        "gemini-3-pro-preview",
        [{"promptFeedback": {"blockReason": "PROHIBITED_CONTENT", "blockReasonMessage": "blocked"}, "responseId": "r",
          "modelVersion": "gemini-3-pro-preview", "usageMetadata": {"promptTokenCount": 8175, "candidatesTokenCount": 0, "totalTokenCount": 8175}}],
        params={"stream_options": {"include_usage": True}},
    )
    assert chunks[0].choices[0].finish_reason == "content_filter"
    assert chunks[0].choices[0].delta.content is None
    usage = next(c.usage for c in chunks if getattr(c, "usage", None))
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (8175, 0, 8175)


def test_gemini_candidate_with_finish_reason_no_content_chat_completion():
    resp = _response(
        {"candidates": [{"finishReason": "NO_IMAGE", "index": 0}], "usageMetadata": {"promptTokenCount": 19, "candidatesTokenCount": 0, "totalTokenCount": 19}},
        "gemini-2.5-flash-image",
    )
    assert len(resp.choices) == 1
    assert resp.choices[0].finish_reason == "content_filter"
    assert resp.choices[0].message.content is None
    assert resp.choices[0].provider_specific_fields["native_finish_reason"] == "NO_IMAGE"


@pytest.mark.parametrize(
    ("google_signal", "expected_provider_specific_fields"),
    [
        ({"candidates": [{"finishReason": "RECITATION", "index": 0}]}, {"native_finish_reason": "RECITATION"}),
        ({"candidates": [{"finishReason": "SAFETY", "index": 0}]}, {"native_finish_reason": "SAFETY"}),
        ({"candidates": [{"finishReason": "IMAGE_SAFETY", "index": 0}]}, {"native_finish_reason": "IMAGE_SAFETY"}),
        ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT", "blockReasonMessage": "blocked"}}, {"block_reason": "PROHIBITED_CONTENT"}),
    ],
)
def test_non_streamed_content_filter_choice_keeps_google_reason(google_signal, expected_provider_specific_fields):
    resp = _response({**google_signal, "usageMetadata": {"promptTokenCount": 23, "candidatesTokenCount": 4, "totalTokenCount": 27}})
    assert len(resp.choices) == 1
    assert resp.choices[0].finish_reason == "content_filter"
    assert resp.choices[0].message.content is None
    assert resp.choices[0].provider_specific_fields == expected_provider_specific_fields
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (23, 4, 27)


@pytest.mark.parametrize(
    "google_signal",
    [
        {"candidates": [{"finishReason": "IMAGE_SAFETY", "index": 0}]},
        {"candidates": [{"finishReason": "SAFETY", "index": 0}]},
        {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
    ],
)
def test_non_streamed_content_filter_reply_counts_thinking_tokens(google_signal):
    resp = _response(
        {**google_signal, "usageMetadata": {"promptTokenCount": 9, "thoughtsTokenCount": 156, "totalTokenCount": 165,
                                            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}]}},
        "gemini-3-pro-image",
    )
    assert resp.choices[0].finish_reason == "content_filter"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (9, 156, 165)
    assert resp.usage.completion_tokens_details.reasoning_tokens == 156
    assert resp.usage.prompt_tokens_details.text_tokens == 9


def test_gemini_candidate_other_finish_reasons_no_content():
    resp = _response({"candidates": [{"finishReason": "MAX_TOKENS", "index": 0}],
                      "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 50, "totalTokenCount": 60}})
    assert len(resp.choices) == 1
    assert resp.choices[0].finish_reason == "length"
    assert resp.choices[0].provider_specific_fields["native_finish_reason"] == "MAX_TOKENS"


def test_gemini_candidate_with_finish_reason_no_content_streaming_chunk():
    chunks = _stream(
        "gemini-2.5-flash-image",
        [{"candidates": [{"finishReason": "NO_IMAGE", "index": 0}], "usageMetadata": {"promptTokenCount": 19, "candidatesTokenCount": 0, "totalTokenCount": 19}}],
    )
    finish = [c for c in chunks if c.choices and c.choices[0].finish_reason]
    assert len(finish) == 1 and len(finish[0].choices) == 1
    assert finish[0].choices[0].finish_reason == "content_filter"
    assert finish[0].choices[0].delta.content is None
    assert getattr(finish[0].choices[0].delta, "tool_calls", None) is None


def test_gemini_multi_candidate_messages_do_not_share_state():
    resp = _response(
        {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Let me check the weather.", "thought": True},
                                                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
                 "finishReason": "STOP", "index": 0},
                {"content": {"role": "model", "parts": [{"text": "It is sunny in Paris."}]}, "finishReason": "STOP", "index": 1},
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 20, "totalTokenCount": 30},
        }
    )
    assert len(resp.choices) == 2
    assert resp.choices[0].finish_reason == "tool_calls"
    assert resp.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert resp.choices[0].message.reasoning_content == "Let me check the weather."
    assert resp.choices[1].finish_reason == "stop"
    assert resp.choices[1].message.content == "It is sunny in Paris."
    assert getattr(resp.choices[1].message, "tool_calls", None) is None
    assert getattr(resp.choices[1].message, "reasoning_content", None) is None
    assert resp.choices[1].provider_specific_fields["native_finish_reason"] == "STOP"


# ---------------------------------------------------------------- errors inside a stream


def _stream_error(error):
    stream = gemini.ChatStream("gemini-2.5-flash")
    with pytest.raises(literllm.APIError) as raised:
        stream.feed("data: " + json.dumps({"error": error}))
    return raised.value


def test_chunk_parser_raises_on_429_error_chunk():
    exc = _stream_error({"code": 429, "message": "Resource exhausted. Please try again later.", "status": "RESOURCE_EXHAUSTED"})
    assert exc.status_code == 429
    assert "RESOURCE_EXHAUSTED" in exc.message and "Resource exhausted" in exc.message


def test_chunk_parser_raises_on_500_error_chunk():
    exc = _stream_error({"code": 500, "message": "Internal error encountered.", "status": "INTERNAL"})
    assert exc.status_code == 500
    assert "INTERNAL" in exc.message


def test_chunk_parser_raises_on_error_chunk_with_minimal_fields():
    assert _stream_error({"code": 429, "message": "Resource exhausted."}).status_code == 429


def test_chunk_parser_normal_chunk_unaffected_by_error_check():
    chunks = _stream(
        "gemini-2.5-flash",
        [{"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}, "index": 0}],
          "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6}}],
    )
    assert chunks[0].choices[0].delta.content == "Hello"


def test_chunk_parser_raises_on_non_dict_error():
    exc = _stream_error("something went wrong")
    assert exc.status_code == 500
    assert "Unexpected error format" in exc.message


def test_chunk_parser_raises_on_string_error_code():
    exc = _stream_error({"code": "429", "message": "Resource exhausted.", "status": "RESOURCE_EXHAUSTED"})
    assert exc.status_code == 429 and isinstance(exc.status_code, int)


def test_chunk_parser_error_chunk_explicit_null_code_uses_500():
    exc = _stream_error({"code": None, "message": "Something went wrong.", "status": "UNKNOWN"})
    assert exc.status_code == 500
    assert "Something went wrong" in exc.message


def test_chunk_parser_error_chunk_non_numeric_code_defaults_to_500():
    exc = _stream_error({"code": "NOT_A_NUMBER", "message": "Malformed.", "status": "INVALID"})
    assert exc.status_code == 500
    assert "Malformed" in exc.message


def test_chunk_parser_error_chunk_empty_dict_defaults_to_500():
    exc = _stream_error({})
    assert exc.status_code == 500
    assert "UNKNOWN" in exc.message and "Unknown error" in exc.message


def test_chunk_parser_error_chunk_non_dict_int_value():
    exc = _stream_error(503)
    assert exc.status_code == 500
    assert "Unexpected error format" in exc.message and "503" in exc.message


def test_chunk_parser_error_chunk_non_dict_null_value():
    exc = _stream_error(None)
    assert exc.status_code == 500
    assert "Unexpected error format" in exc.message


def test_mid_stream_429_error_raises_during_iteration(wire):
    wire.reply(
        sse=[
            json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "Let me think about this...", "thought": True}]}, "index": 0}],
                        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}}),
            json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "I'll generate the image now.", "thought": True}]}, "index": 0}],
                        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 12, "totalTokenCount": 22}}),
            json.dumps({"error": {"code": 429, "message": "Resource exhausted. Please try again later.", "status": "RESOURCE_EXHAUSTED"}}),
        ]
    )
    results = []
    with pytest.raises(literllm.APIError) as raised:
        for chunk in literllm.completion(model="gemini/gemini-2.5-flash", messages=USER, stream=True, api_key=KEY, api_base=_base(wire)):
            results.append(chunk)
    assert len(results) >= 1
    assert raised.value.status_code == 429
    assert "RESOURCE_EXHAUSTED" in raised.value.message


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("status_code", "expected_exception"),
    [
        (400, literllm.BadRequestError),
        (401, literllm.AuthenticationError),
        (403, literllm.BadRequestError),
        (404, literllm.NotFoundError),
        (408, literllm.Timeout),
        (429, literllm.RateLimitError),
        (500, literllm.InternalServerError),
        (502, literllm.APIConnectionError),
        (503, literllm.ServiceUnavailableError),
    ],
)
def test_gemini_error_status_codes_map_to_exceptions(wire, status_code, expected_exception):
    wire.reply(status=status_code, body=f"API Error {status_code}".encode())
    with pytest.raises(expected_exception) as exc_info:
        literllm.completion(model="gemini/gemini-pro", messages=USER, api_key=KEY, api_base=_base(wire))
    assert "GeminiException" in str(exc_info.value)
    assert "VertexAIException" not in str(exc_info.value)


def test_gemini_exception_message_format(wire):
    wire.reply(status=400, body=b"Invalid API key provided")
    with pytest.raises(literllm.BadRequestError) as exc_info:
        literllm.completion(model="gemini/gemini-pro", messages=USER, api_key=KEY, api_base=_base(wire))
    assert "GeminiException" in str(exc_info.value)
    assert "VertexAIException" not in str(exc_info.value)


def test_vertex_ai_streaming_bad_request_is_not_wrapped(wire):
    wire.reply(status=400, json={"error": {"code": 400, "message": "bad input", "status": "INVALID_ARGUMENT"}})
    with pytest.raises(literllm.BadRequestError) as exc_info:
        next(iter(literllm.completion(model="gemini/gemini-3-pro-preview", messages=USER, stream=True, api_key=KEY, api_base=_base(wire))))
    assert exc_info.value.status_code == 400


def test_transform_response_does_not_leak_body_on_parse_failure(wire):
    wire.reply(json=[{"candidates": [{"content": {"parts": [{"text": "secret content"}]}}]}])
    with pytest.raises(literllm.APIError) as exc_info:
        literllm.completion(model="gemini/gemini-pro", messages=USER, api_key=KEY, api_base=_base(wire))
    assert "secret content" not in str(exc_info.value)
    assert "Error converting to valid response block" in str(exc_info.value)


# ---------------------------------------------------------------- through completion()


def test_gemini_finish_reason(wire):
    wire.reply(json={"candidates": [{"content": {"parts": [{"text": "Answer"}]}, "finishReason": "MAX_TOKENS"}],
                     "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}})
    response = literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "Provide a brief answer."}],
                                   api_key=KEY, api_base=_base(wire))
    assert wire.requests[-1].path.endswith("/models/gemini-2.5-flash:generateContent")
    assert response.choices[0].finish_reason == "length"


GEMINI_IMAGE_RESPONSE = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [
                {"text": "Here is a banana wearing a LiteLLM costume."},
                {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAANSUhEUg=="}},
            ]},
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1295, "totalTokenCount": 1308},
    "modelVersion": "gemini-2.5-flash-image",
    "responseId": "Vx7oaJ2sK9mKz7IP3uWg0Ak",
}
BANANA = [{"role": "user", "content": "Generate an image of a banana wearing a costume that says LiteLLM"}]


def test_gemini_image_generation_async(wire):
    wire.reply(json=GEMINI_IMAGE_RESPONSE)
    response = asyncio.run(literllm.acompletion(model="gemini/gemini-2.5-flash-image", messages=BANANA, api_key=KEY, api_base=_base(wire)))
    assert response.choices[0].message.content == "Here is a banana wearing a LiteLLM costume."
    assert response.choices[0].message.images == [
        {"image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==", "detail": "auto"}, "index": 0, "type": "image_url"}
    ]


async def _collect(stream):
    return [chunk async for chunk in stream]


def test_gemini_image_generation_async_stream(wire):
    wire.reply(
        sse=[
            json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAANSUhEUg=="}}]}, "index": 0}],
                        "usageMetadata": {"promptTokenCount": 13, "totalTokenCount": 13}, "modelVersion": "gemini-2.5-flash-image"}),
            json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0}],
                        "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1290, "totalTokenCount": 1303}, "modelVersion": "gemini-2.5-flash-image"}),
        ]
    )

    async def run():
        return await _collect(await literllm.acompletion(model="gemini/gemini-2.5-flash-image", messages=BANANA, stream=True, api_key=KEY, api_base=_base(wire)))

    chunks = asyncio.run(run())
    assert [getattr(chunk.choices[0].delta, "images", None) for chunk in chunks] == [
        [{"image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==", "detail": "auto"}, "index": 0, "type": "image_url"}],
        None,
    ]
    assert chunks[-1].choices[0].finish_reason == "stop"


GEMINI_THOUGHT_IMAGE_PARTS = [
    {"text": "Sketching the layout first", "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "ZHJhZnQ="}, "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "ZmluYWw="}, "thoughtSignature": "c2ln"},
]
GEMINI_THOUGHT_TEXT_BLOCK = {"type": "thinking", "thinking": "Sketching the layout first"}
GEMINI_FINAL_IMAGE = {
    "image_url": {"url": "data:image/png;base64,ZmluYWw=", "detail": "auto"},
    "index": 0,
    "type": "image_url",
    "provider_specific_fields": {"thought_signature": "c2ln"},
}
GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS = [
    {"text": "Sketching the layout first", "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "Zmlyc3Q="}, "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "ZHJhZnQ="}, "thought": True},
]
GEMINI_LAST_THOUGHT_IMAGE = {"image_url": {"url": "data:image/png;base64,ZHJhZnQ=", "detail": "auto"}, "index": 0, "type": "image_url"}
GEMINI_TRUNCATED_USAGE = {"promptTokenCount": 13, "candidatesTokenCount": 64, "totalTokenCount": 77}
WINDOW = [{"role": "user", "content": "Draw a window"}]


def _acomplete(wire, **kw):
    return asyncio.run(literllm.acompletion(model="gemini/gemini-3.1-flash-image", messages=WINDOW, api_key=KEY, api_base=_base(wire), **kw))


def _astream(wire, **kw):
    async def run():
        return await _collect(await literllm.acompletion(model="gemini/gemini-3.1-flash-image", messages=WINDOW, stream=True, api_key=KEY, api_base=_base(wire), **kw))

    return asyncio.run(run())


def _streamed_images(chunks):
    return [images for chunk in chunks if chunk.choices and (images := getattr(chunk.choices[0].delta, "images", None))]


def test_gemini_image_generation_leaves_thought_images_out_of_images_and_thinking_blocks(wire):
    wire.reply(json={"candidates": [{"content": {"role": "model", "parts": GEMINI_THOUGHT_IMAGE_PARTS}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1290, "totalTokenCount": 1303}})
    response = _acomplete(wire)
    assert response.choices[0].message.images == [GEMINI_FINAL_IMAGE]
    assert response.choices[0].message.reasoning_content == "Sketching the layout first"
    assert response.choices[0].message.thinking_blocks == [GEMINI_THOUGHT_TEXT_BLOCK]


def test_gemini_image_generation_stream_leaves_thought_images_out_of_images(wire):
    wire.reply(sse=[json.dumps({"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0}]}) for p in GEMINI_THOUGHT_IMAGE_PARTS]
               + [json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0}],
                              "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1290, "totalTokenCount": 1303}})])
    assert _streamed_images(_astream(wire)) == [[GEMINI_FINAL_IMAGE]]


def test_gemini_image_generation_cut_off_before_final_image_returns_last_thought_image(wire):
    wire.reply(json={"candidates": [{"content": {"role": "model", "parts": GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS}, "finishReason": "MAX_TOKENS"}],
                     "usageMetadata": GEMINI_TRUNCATED_USAGE})
    response = _acomplete(wire, max_tokens=64)
    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.images == [GEMINI_LAST_THOUGHT_IMAGE]


@pytest.mark.parametrize("native_finish_reason", ["IMAGE_SAFETY", "IMAGE_RECITATION", "NO_IMAGE"])
def test_gemini_image_generation_stream_blocked_before_final_image_sends_no_thought_image(wire, native_finish_reason):
    wire.reply(sse=[json.dumps({"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0}]}) for p in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS]
               + [json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": native_finish_reason, "index": 0}],
                              "usageMetadata": GEMINI_TRUNCATED_USAGE})])
    chunks = _astream(wire)
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["content_filter"]
    assert _streamed_images(chunks) == []


@pytest.mark.parametrize("native_finish_reason", ["IMAGE_RECITATION", "NO_IMAGE"])
def test_gemini_image_generation_blocked_before_final_image_returns_no_thought_image(wire, native_finish_reason):
    wire.reply(json={"candidates": [{"content": {"role": "model", "parts": GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS}, "finishReason": native_finish_reason}],
                     "usageMetadata": GEMINI_TRUNCATED_USAGE})
    response = _acomplete(wire)
    assert response.choices[0].finish_reason == "content_filter"
    assert not getattr(response.choices[0].message, "images", None)


def test_gemini_thinking(wire):
    wire.reply(json={"candidates": [{"content": {"parts": [{"text": "42"}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}})
    response = literllm.completion(
        model="gemini/gemini-2.5-flash",
        messages=[
            {"role": "user", "content": "What is six times seven?"},
            {"role": "assistant", "content": "The answer is 42.", "reasoning_content": "I added six times seven."},
            {"role": "user", "content": "Confirm the result."},
        ],
        api_key=KEY,
        api_base=_base(wire),
    )
    assert wire.requests[-1].json()["contents"][1] == {
        "role": "model",
        "parts": [{"thought": True, "text": "I added six times seven."}, {"text": "The answer is 42."}],
    }
    assert response.choices[0].message.content == "42"


def test_gemini_with_empty_function_call_arguments(wire):
    wire.reply(json=_ok_reply())
    literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "Call ping"}],
                        tools=[{"type": "function", "function": {"name": "ping", "parameters": ""}}], api_key=KEY, api_base=_base(wire))
    assert wire.requests[-1].json()["tools"] == [{"function_declarations": [{"name": "ping", "parameters": {"type": "object"}}]}]


def test_gemini_tool_use(wire):
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Retrieve current weather for a specific location",
            "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country, e.g., Lima, Peru"}}, "required": ["location"]},
        },
    }
    wire.reply(sse=[json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"location": "Lima, Peru"}}}]},
                                                "finishReason": "STOP", "index": 0}],
                                "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 10, "totalTokenCount": 90}, "modelVersion": "gemini-2.5-flash"})])
    chunks = list(literllm.completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What's the weather like in Lima, Peru today?"}],
        tools=[weather_tool], stream=True, stream_options={"include_usage": True}, api_key=KEY, api_base=_base(wire),
    ))
    calls = chunks[0].choices[0].delta.tool_calls
    assert [(c.function.name, json.loads(c.function.arguments)) for c in calls] == [("get_weather", {"location": "Lima, Peru"})]
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["tool_calls"]


CUT_STREAM_PARTS = {
    "text": {"text": "One, two,"},
    "thought": {"text": "Thinking about the request", "thought": True},
    "tool_call": {"functionCall": {"name": "get_weather", "args": {"location": "Lima, Peru"}}},
}


def _stream_chunk(part, finish_reason=None):
    candidate = {"content": {"role": "model", "parts": [part]}, "index": 0}
    if finish_reason is None:
        return {"candidates": [candidate]}
    return {"candidates": [{**candidate, "finishReason": finish_reason}], "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 4, "totalTokenCount": 12}}


def _finish_reasons(wire, *events):
    wire.reply(sse=[json.dumps(e) for e in events])
    response = literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "Count to three"}], stream=True, api_key=KEY, api_base=_base(wire))
    return [c.choices[0].finish_reason for c in response if c.choices and c.choices[0].finish_reason]


def test_gemini_stream_that_ends_on_an_unspecified_finish_reason_still_completes(wire):
    assert _finish_reasons(wire, _stream_chunk({"text": "One, two,"}, finish_reason="FINISH_REASON_UNSPECIFIED")) == ["stop"]


@pytest.mark.parametrize(("first_part", "expected"), [(CUT_STREAM_PARTS["text"], "stop"), (CUT_STREAM_PARTS["tool_call"], "tool_calls")], ids=["text", "tool_call"])
def test_gemini_stream_that_names_its_finish_after_earlier_chunks_completes(wire, first_part, expected):
    assert _finish_reasons(wire, _stream_chunk(first_part), _stream_chunk({"text": ""}, finish_reason="STOP")) == [expected]


@pytest.mark.parametrize("part", CUT_STREAM_PARTS.values(), ids=CUT_STREAM_PARTS.keys())
def test_gemini_stream_cut_before_any_finish_reason_raises(wire, part):
    with pytest.raises(literllm.APIError, match="Stream ended before a finish_reason was received"):
        _finish_reasons(wire, _stream_chunk(part))


def test_system_message_with_no_user_message(wire):
    wire.reply(json={"candidates": [{"content": {"role": "model", "parts": [{"text": "I will be good."}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 5, "totalTokenCount": 11}})
    response = literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "system", "content": "Be a good bot!"}], api_key=KEY, api_base=_base(wire))
    assert wire.requests[-1].json() == {
        "contents": [{"role": "user", "parts": [{"text": "."}]}],
        "system_instruction": {"parts": [{"text": "Be a good bot!"}]},
    }
    assert response.choices[0].message.content == "I will be good."


def test_gemini_stream_keeps_text_and_usage_when_a_part_contains_a_unicode_line_separator(wire):
    wire.reply(sse=[
        json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "line one\u2028line two"}]}}]}, ensure_ascii=False),
        json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": " and three"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18}}),
    ])
    received = list(literllm.completion(model="gemini/gemini-2.5-flash", messages=USER, stream=True, stream_options={"include_usage": True}, api_key=KEY, api_base=_base(wire)))
    usage = next(c.usage for c in reversed(received) if getattr(c, "usage", None))
    assert "".join(c.choices[0].delta.content or "" for c in received if c.choices) == "line one\u2028line two and three"
    assert (usage.prompt_tokens, usage.completion_tokens) == (10, 8)


# ---------------------------------------------------------------- grounding metadata and annotations

GEMINI_GROUNDING_METADATA = {
    "webSearchQueries": ["capital of France"],
    "searchEntryPoint": {"renderedContent": '<div class="container"></div>'},
    "groundingChunks": [{"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AbF9w", "title": "wikipedia.org"}}],
    "groundingSupports": [{"segment": {"startIndex": 0, "endIndex": 30, "text": "The capital of France is Paris."}, "groundingChunkIndices": [0]}],
}


def test_url_context(wire):
    metadata = {"urlMetadata": [{"retrievedUrl": "https://www.iana.org/domains/reserved", "urlRetrievalStatus": "URL_RETRIEVAL_STATUS_SUCCESS"}]}
    wire.reply(json={"candidates": [{"content": {"parts": [{"text": "Reserved domains are for examples."}]}, "finishReason": "STOP", "urlContextMetadata": metadata}],
                     "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}})
    response = literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "What is this page about?"}],
                                   tools=[{"urlContext": {}}], api_key=KEY, api_base=_base(wire))
    assert wire.requests[-1].json()["tools"] == [{"url_context": {}}]
    assert response.vertex_ai_url_context_metadata == [metadata]
    assert response._hidden_params["vertex_ai_url_context_metadata"] == [metadata]


def test_gemini_openai_web_search_tool_to_google_search(wire):
    wire.reply(json={"candidates": [{"content": {"role": "model", "parts": [{"text": "The capital of France is Paris."}]}, "finishReason": "STOP",
                                     "groundingMetadata": GEMINI_GROUNDING_METADATA}],
                     "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 7, "totalTokenCount": 15}})
    response = literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "What is the capital of France?"}],
                                   tools=[{"type": "web_search"}], api_key=KEY, api_base=_base(wire))
    assert wire.requests[-1].json()["tools"] == [{"googleSearch": {}}]
    assert response.vertex_ai_grounding_metadata == [GEMINI_GROUNDING_METADATA]


def test_gemini_with_grounding(wire):
    wire.reply(sse=[
        json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "The capital of France is Paris."}]}, "index": 0}],
                    "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 7, "totalTokenCount": 15}}),
        json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0, "groundingMetadata": GEMINI_GROUNDING_METADATA}],
                    "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 7, "totalTokenCount": 15}}),
    ])
    chunks = list(literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "What is the capital of France?"}],
                                      tools=[{"googleSearch": {}}], stream=True, stream_options={"include_usage": True}, api_key=KEY, api_base=_base(wire)))
    complete = literllm.stream_chunk_builder(chunks)
    assert wire.requests[-1].json()["tools"] == [{"googleSearch": {}}]
    assert complete.choices[0].message.content == "The capital of France is Paris."
    assert complete.usage.prompt_tokens_details.web_search_requests == 1


WEATHER_GROUNDING = {
    "webSearchQueries": ["weather San Francisco today"],
    "searchEntryPoint": {"renderedContent": "<div>Search results</div>"},
    "groundingChunks": [{"web": {"uri": "https://www.google.com/search?q=weather+in+San+Francisco,+CA",
                                 "title": "Weather information for San Francisco, CA", "domain": "google.com"}}],
    "groundingSupports": [{"segment": {"startIndex": 0, "endIndex": 50, "text": "The weather in San Francisco today is clear."},
                           "groundingChunkIndices": [0], "confidenceScores": [0.95]}],
}


def test_vertex_ai_process_candidates_with_grounding_metadata():
    response = _response(
        {"candidates": [{"content": {"role": "model", "parts": [{"text": " rain during the day."}]}, "finishReason": "STOP",
                         "groundingMetadata": {**WEATHER_GROUNDING, "retrievalMetadata": {}}}], "usageMetadata": {}}
    )
    assert isinstance(response.vertex_ai_grounding_metadata, list)
    assert len(response.vertex_ai_grounding_metadata) == 1


def test_set_stream_metadata_mirrors_non_streaming_safety_field_names():
    ratings = [{"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"}]
    chunks = _stream("gemini-2.5-flash", [{"candidates": [{"content": {"parts": [{"text": "hi"}]}, "safetyRatings": ratings}]}])
    chunk = chunks[0]
    assert chunk.vertex_ai_safety_ratings == [ratings]
    assert chunk.vertex_ai_safety_results == [ratings]
    assert chunk._hidden_params["vertex_ai_safety_ratings"] == [ratings]
    assert chunk._hidden_params["vertex_ai_safety_results"] == [ratings]


def test_vertex_ai_annotation_streaming_events():
    chunks = _stream(
        "gemini-2.5-flash",
        [{"candidates": [{"content": {"parts": [{"text": "The weather in San Francisco today is clear."}]}, "groundingMetadata": WEATHER_GROUNDING}],
          "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 15, "totalTokenCount": 25}}],
    )
    assert len(chunks[0].choices) == 1
    annotation = chunks[0].choices[0].delta.annotations[0]
    assert annotation["type"] == "url_citation"
    assert (annotation["url_citation"]["start_index"], annotation["url_citation"]["end_index"]) == (0, 50)
    assert "google.com" in annotation["url_citation"]["url"]
    assert "Weather information" in annotation["url_citation"]["title"]


def test_vertex_ai_annotation_conversion():
    metadata = {
        "webSearchQueries": ["weather San Francisco", "current time San Francisco"],
        "groundingChunks": [
            {"web": {"uri": "https://www.google.com/search?q=weather+in+San+Francisco,+CA", "title": "Weather information for San Francisco, CA"}},
            {"web": {"uri": "https://www.google.com/search?q=time+in+San+Francisco,+CA", "title": "Current time in San Francisco, CA"}},
        ],
        "groundingSupports": [
            {"segment": {"startIndex": 0, "endIndex": 30}, "groundingChunkIndices": [0]},
            {"segment": {"startIndex": 32, "endIndex": 60}, "groundingChunkIndices": [0]},
            {"segment": {"startIndex": 62, "endIndex": 85}, "groundingChunkIndices": [1]},
        ],
    }
    annotations = gemini.grounding_annotations([metadata], "The weather in San Francisco is currently 72°F and the time is 2:30 PM")
    assert [(a["url_citation"]["start_index"], a["url_citation"]["end_index"]) for a in annotations] == [(0, 30), (32, 60), (62, 85)]
    assert all(a["type"] == "url_citation" and "google.com" in a["url_citation"]["url"] for a in annotations)
    assert "Weather information" in annotations[1]["url_citation"]["title"]
    assert "Current time" in annotations[2]["url_citation"]["title"]


@pytest.mark.parametrize(
    "indices, expected_indices",
    [([2, 0], [2, 0]), ([1, 99, -1, 2, 0], [2, 0]), ([0], [0]), ([], []), ([1, 99], [])],
    ids=["multiple-sources", "non-web-first", "single-source", "empty", "no-web"],
)
def test_grounding_annotations_preserve_all_web_sources(indices, expected_indices):
    chunks = [
        {"web": {"uri": "https://example.com/first", "title": "First"}},
        {"retrievedContext": {"uri": "gs://documents/source"}},
        {"web": {"uri": "https://example.com/second", "title": "Second"}},
    ]
    metadata = {"groundingChunks": chunks, "groundingSupports": [{"segment": {"startIndex": 4, "endIndex": 11}, "groundingChunkIndices": indices}]}
    expected = [
        {"type": "url_citation", "url_citation": {"start_index": 4, "end_index": 11, "url": chunks[i]["web"]["uri"], "title": chunks[i]["web"]["title"]}}
        for i in expected_indices
    ]
    assert json.dumps(gemini.grounding_annotations([metadata], "The passage")) == json.dumps(expected)


def test_vertex_ai_annotation_empty_grounding_metadata():
    assert gemini.grounding_annotations([{}], "test content") == []
    chunk = {"web": {"uri": "https://example.com", "title": "Test"}}
    assert gemini.grounding_annotations([{"webSearchQueries": ["test query"], "groundingChunks": [chunk]}], "test content") == []
    assert gemini.grounding_annotations([{"webSearchQueries": ["test query"], "groundingChunks": [chunk], "groundingSupports": []}], "test content") == []


@pytest.mark.parametrize("chunk_indices", [[0, 1], [2, 1, 0]])
def test_grounding_support_preserves_every_web_source(chunk_indices):
    metadata = {
        "groundingChunks": [
            {"web": {"uri": "https://example.com/a", "title": "A"}},
            {"web": {"uri": "https://example.com/b", "title": "B"}},
            {"retrievedContext": {"uri": "gs://document"}},
        ],
        "groundingSupports": [
            {"segment": {"startIndex": 0, "endIndex": 5}, "groundingChunkIndices": chunk_indices},
            {"segment": {"startIndex": 6, "endIndex": 11}, "groundingChunkIndices": [1]},
        ],
    }
    expected_sources = [(i, 0, 5) for i in chunk_indices if i in (0, 1)] + [(1, 6, 11)]
    assert gemini.grounding_annotations([metadata], "First claim") == [
        {"type": "url_citation", "url_citation": {"start_index": s, "end_index": e,
                                                  "url": metadata["groundingChunks"][i]["web"]["uri"], "title": metadata["groundingChunks"][i]["web"]["title"]}}
        for i, s, e in expected_sources
    ]


def test_vertex_ai_streaming_response_id():
    chunks = _stream(
        "gemini-pro",
        [{"responseId": "vertex_ai_response_stream_123", "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello streaming!"}]}, "finishReason": "STOP"}],
          "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18}}],
    )
    assert chunks[0].id == "vertex_ai_response_stream_123"


def test_process_candidates_merges_thought_signatures_and_server_side_tools():
    message = _message(
        [
            {"text": "the weather is sunny", "thoughtSignature": "sig-text"},
            {"toolCall": {"toolType": "google_search", "id": "tool-1", "args": {"query": "weather"}}},
        ]
    )
    assert message.provider_specific_fields["thought_signatures"] == ["sig-text"]
    assert message.provider_specific_fields["server_side_tool_invocations"][0]["id"] == "tool-1"


# ---------------------------------------------------------------- streamed thought images

THOUGHT_IMAGE_STREAMS = [
    pytest.param(
        [*({"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0}]} for p in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS),
         {"candidates": [{"content": {"role": "model", "parts": [{"text": "", "thoughtSignature": "c2ln"}]}, "finishReason": "MAX_TOKENS", "index": 0}],
          "usageMetadata": GEMINI_TRUNCATED_USAGE}],
        "length", id="finish-in-its-own-chunk"),
    pytest.param(
        [*({"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0}]} for p in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS[:-1]),
         {"candidates": [{"content": {"role": "model", "parts": GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS[-1:]}, "finishReason": "MAX_TOKENS", "index": 0}],
          "usageMetadata": GEMINI_TRUNCATED_USAGE}],
        "length", id="finish-with-the-last-thought-image"),
    pytest.param(
        [*({"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0}]} for p in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS),
         {"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "FINISH_REASON_UNSPECIFIED", "index": 0}],
          "usageMetadata": GEMINI_TRUNCATED_USAGE}],
        "stop", id="finish-reason-unspecified"),
]


@pytest.mark.parametrize(("events", "finish_reason"), THOUGHT_IMAGE_STREAMS)
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
def test_gemini_image_generation_stream_cut_off_before_final_image_sends_last_thought_image(wire, events, finish_reason, sync):
    wire.reply(sse=[json.dumps({**e, "responseId": "gemini-response"}) for e in events])
    if sync:
        chunks = list(literllm.completion(model="gemini/gemini-3.1-flash-image", messages=WINDOW, stream=True, api_key=KEY, api_base=_base(wire)))
    else:
        chunks = _astream(wire)
    assert {c.id for c in chunks} == {"gemini-response"}
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == [finish_reason]
    assert _streamed_images(chunks) == [[GEMINI_LAST_THOUGHT_IMAGE]]


# ---------------------------------------------------------------- search tools next to functions

EXEC_TOOL = {"type": "function", "function": {"name": "exec_command", "description": "Run a command",
                                              "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
SEARCH_NEXT_TO_FUNCTIONS = {
    "web_search_tool": ({"tools": [{"type": "web_search"}, EXEC_TOOL]}, "googleSearch"),
    "web_search_preview_tool": ({"tools": [EXEC_TOOL, {"type": "web_search_preview"}]}, "googleSearch"),
    "google_search_tool": ({"tools": [{"googleSearch": {}}, EXEC_TOOL]}, "googleSearch"),
    "url_context_tool": ({"tools": [EXEC_TOOL, {"urlContext": {}}]}, "url_context"),
    "enterprise_web_search_tool": ({"tools": [{"enterpriseWebSearch": {}}, EXEC_TOOL]}, "enterpriseWebSearch"),
    "web_search_options": ({"tools": [EXEC_TOOL], "web_search_options": {}}, "googleSearch"),
}
SEARCH_WITH_FUNCTIONS = "supports_search_tools_with_functions"
RELEASE = [{"role": "user", "content": "Find the newest LiteLLM release, then echo it"}]


def _search_body(model, params):
    return gemini.chat_body(model, RELEASE, deepcopy(dict(params)))


@pytest.mark.parametrize("model", ["gemini-3-flash-preview", "gemini-3.1-pro-preview"])
@pytest.mark.parametrize(("params", "search_key"), SEARCH_NEXT_TO_FUNCTIONS.values(), ids=SEARCH_NEXT_TO_FUNCTIONS)
def test_gemini_3_keeps_search_tools_next_to_function_tools(params, search_key, model):
    body = _search_body(model, params)
    assert _tool_keys(body) == {"function_declarations", search_key}
    assert body.get("toolConfig") == {"includeServerSideToolInvocations": True}


def test_gemini_3_adds_the_server_side_flag_next_to_an_auto_tool_choice():
    function_only = _search_body("gemini-3-flash-preview", {"tools": [EXEC_TOOL], "tool_choice": "auto"})
    mixed = _search_body("gemini-3-flash-preview", {"tools": [EXEC_TOOL], "web_search_options": {}, "tool_choice": "auto"})
    assert _tool_keys(mixed) == {"function_declarations", "googleSearch"}
    assert mixed.get("toolConfig") == {**function_only.get("toolConfig", {}), "includeServerSideToolInvocations": True}


@pytest.mark.parametrize("params", [p for p, _ in SEARCH_NEXT_TO_FUNCTIONS.values()], ids=SEARCH_NEXT_TO_FUNCTIONS)
@pytest.mark.parametrize("tool_choice", ["required", "none", {"type": "function", "function": {"name": "exec_command"}}],
                         ids=["required", "none", "named_function"])
def test_gemini_3_drops_search_next_to_functions_when_tool_choice_pins_the_function_mode(tool_choice, params):
    function_only = _search_body("gemini-3-flash-preview", {"tools": [EXEC_TOOL], "tool_choice": tool_choice})
    mixed = _search_body("gemini-3-flash-preview", {**params, "tool_choice": tool_choice})
    assert _tool_keys(mixed) == {"function_declarations"}
    assert mixed.get("toolConfig") == function_only.get("toolConfig")


@pytest.mark.parametrize("params", [{"tools": [EXEC_TOOL]}, {"tools": [{"type": "web_search"}]}, {"web_search_options": {}}],
                         ids=["function_tools_only", "search_tool_only", "web_search_options_only"])
def test_gemini_3_sends_no_server_side_flag_when_tools_do_not_mix(params):
    body = _search_body("gemini-3-flash-preview", params)
    assert body.get("tools")
    assert "toolConfig" not in body


@pytest.mark.parametrize(("params", "search_key"), SEARCH_NEXT_TO_FUNCTIONS.values(), ids=SEARCH_NEXT_TO_FUNCTIONS)
@pytest.mark.parametrize("model", ["gemini-2.5-pro"], ids=["studio_gemini_2"])
def test_search_tools_next_to_function_tools_still_drop_below_gemini_3(model, params, search_key):
    body = _search_body(model, params)
    assert _tool_keys(body) == {"function_declarations"}
    assert "toolConfig" not in body


@pytest.mark.parametrize(
    ("rows", "keeps_search"),
    [
        ({"{bare}": {SEARCH_WITH_FUNCTIONS: False}}, False),
        ({"{provider}/{bare}": {SEARCH_WITH_FUNCTIONS: False}}, False),
        ({"{provider}/{bare}": {"mode": "chat"}, "{bare}": {SEARCH_WITH_FUNCTIONS: True}}, True),
        ({"{provider}/{bare}": {SEARCH_WITH_FUNCTIONS: True}, "{bare}": {SEARCH_WITH_FUNCTIONS: False}}, True),
        ({"{provider}/{bare}": {SEARCH_WITH_FUNCTIONS: False}, "{bare}": {SEARCH_WITH_FUNCTIONS: True}}, False),
        ({"{bare}": {"supports_function_calling": True}}, False),
        ({}, False),
    ],
    ids=["bare_row_false", "route_row_false", "route_row_silent", "route_row_true_wins", "route_row_false_wins",
         "function_calling_alone", "no_rows"],
)
def test_search_stays_next_to_functions_only_when_the_cost_map_flags_the_model(rows, keeps_search, monkeypatch):
    for key, row in rows.items():
        monkeypatch.setitem(literllm.model_cost, key.format(provider="gemini", bare="gemini-3.9-zeta"), dict(row))
    body = _search_body("gemini-3.9-zeta", {"tools": [{"type": "web_search"}, EXEC_TOOL]})
    assert _tool_keys(body) == ({"function_declarations", "googleSearch"} if keeps_search else {"function_declarations"})
    assert ("toolConfig" in body) is keeps_search


def test_every_row_that_keeps_search_next_to_functions_bills_each_search_query():
    flagged = {name: row for name, row in literllm.model_cost.items() if row.get(SEARCH_WITH_FUNCTIONS) is True}
    assert [
        name for name, row in flagged.items()
        if not (row.get("web_search_billing_unit") == "per_query" and row.get("search_context_cost_per_query"))
    ] == []


# ---------------------------------------------------------------- Google's reason codes

REASON_USAGE = {"promptTokenCount": 11, "candidatesTokenCount": 5, "totalTokenCount": 16}


def _text_frame(text):
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}]}


def _finished(candidate):
    return {"candidates": [{**candidate, "index": 0}], "usageMetadata": REASON_USAGE}


def _note(fields, key, note):
    return {**fields, **({key: note} if note is not None else {})}


def _flagged(reason, note=None):
    candidate = _note({"finishReason": reason}, "finishMessage", note)
    return dict(document=_finished(candidate), frames=(_text_frame("Waves fold "), _finished(candidate)), text="Waves fold ",
                finish_reason="content_filter", reason_fields={"native_finish_reason": reason}, note=note)


def _blocked(reason, note=None):
    blocked = {"promptFeedback": _note({"blockReason": reason}, "blockReasonMessage", note), "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9}}
    return dict(document=blocked, frames=(blocked,), text="", finish_reason="content_filter", reason_fields={"block_reason": reason}, note=note)


def _after_text(native, finish_reason, note=None):
    finish = _note({"finishReason": native}, "finishMessage", note)
    return dict(document=_finished({"content": {"role": "model", "parts": [{"text": "Waves fold silver light."}]}, **finish}),
                frames=(_text_frame("Waves fold "), _text_frame("silver light."), _finished(finish)),
                text="Waves fold silver light.", finish_reason=finish_reason, reason_fields={"native_finish_reason": native}, note=note)


NOTE_OUTCOMES = [
    pytest.param(_flagged("SAFETY", "Candidate was blocked for safety."), id="flagged_with_note"),
    pytest.param(_blocked("PROHIBITED_CONTENT", "Prompt was blocked."), id="blocked_with_note"),
    pytest.param(_after_text("MALFORMED_FUNCTION_CALL", "stop", "Malformed function call: print(default_api.lookup(city='Paris'"),
                 id="malformed_function_call_with_note"),
]
REASON_OUTCOMES = [
    *NOTE_OUTCOMES,
    pytest.param(_flagged("RECITATION"), id="flagged_without_note"),
    pytest.param(_blocked("SAFETY"), id="blocked_without_note"),
    pytest.param(_after_text("STOP", "stop"), id="stop"),
    pytest.param(_after_text("MALFORMED_FUNCTION_CALL", "stop"), id="malformed_function_call"),
]
SEA = [{"role": "user", "content": "Describe the sea."}]


def _reason_stream(wire, outcome, is_async):
    wire.reply(sse=[json.dumps(f) for f in outcome["frames"]])
    kw = dict(model="gemini/gemini-3.8-flash", messages=SEA, stream=True, stream_options={"include_usage": True}, api_key=KEY, api_base=_base(wire))
    if is_async:
        async def run():
            return await _collect(await literllm.acompletion(**kw))

        return asyncio.run(run())
    return list(literllm.completion(**kw))


def _reason_completion(wire, outcome):
    wire.reply(json=outcome["document"])
    return literllm.completion(model="gemini/gemini-3.8-flash", messages=SEA, api_key=KEY, api_base=_base(wire))


def _choices(chunks):
    return [c for chunk in chunks for c in chunk.choices]


def _finish_choices(chunks):
    return [c for c in _choices(chunks) if c.finish_reason]


def _dump(obj):
    return json.dumps(obj.model_dump(), default=str)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", REASON_OUTCOMES)
def test_streamed_finish_chunk_and_rebuilt_choice_carry_google_reason(wire, outcome, is_async):
    chunks = _reason_stream(wire, outcome, is_async)
    finish = _finish_choices(chunks)
    assert len(finish) == 1
    assert getattr(finish[0], "provider_specific_fields", None) == outcome["reason_fields"]
    rebuilt = literllm.stream_chunk_builder(list(chunks))
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == outcome["reason_fields"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", REASON_OUTCOMES)
def test_streamed_google_outcome_keeps_text_finish_reason_and_usage(wire, outcome, is_async):
    chunks = _reason_stream(wire, outcome, is_async)
    assert "".join(c.delta.content or "" for c in _choices(chunks)) == outcome["text"]
    assert [c.finish_reason for c in _finish_choices(chunks)] == [outcome["finish_reason"]]
    usage = next(chunk.usage for chunk in reversed(chunks) if getattr(chunk, "usage", None))
    meta = outcome["frames"][-1]["usageMetadata"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        meta["promptTokenCount"], meta.get("candidatesTokenCount", 0), meta["totalTokenCount"])


@pytest.mark.parametrize("outcome", REASON_OUTCOMES)
def test_non_streamed_choice_carries_only_googles_reason_code(wire, outcome):
    response = _reason_completion(wire, outcome)
    assert response.choices[0].finish_reason == outcome["finish_reason"]
    assert response.choices[0].provider_specific_fields == outcome["reason_fields"]


@pytest.mark.parametrize("outcome", NOTE_OUTCOMES)
def test_non_streamed_response_never_contains_googles_free_text_note(wire, outcome):
    assert outcome["note"] not in _dump(_reason_completion(wire, outcome))


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", NOTE_OUTCOMES)
def test_streamed_chunks_and_rebuilt_response_never_contain_googles_free_text_note(wire, outcome, is_async):
    chunks = _reason_stream(wire, outcome, is_async)
    assert [c for c in chunks if outcome["note"] in _dump(c)] == []
    assert outcome["note"] not in _dump(literllm.stream_chunk_builder(list(chunks)))


SAFETY_FINISH = {"finishReason": "SAFETY"}


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("trailing_frame", [
    pytest.param({"usageMetadata": REASON_USAGE}, id="usage_only"),
    pytest.param({**_text_frame(""), "usageMetadata": REASON_USAGE}, id="candidate_without_finish_reason"),
])
def test_streamed_named_finish_keeps_its_reason_when_a_frame_follows_it(wire, trailing_frame, is_async):
    outcome = dict(frames=(_text_frame("Waves fold "), _finished(SAFETY_FINISH), trailing_frame))
    chunks = _reason_stream(wire, outcome, is_async)
    finish = _finish_choices(chunks)
    assert [c.finish_reason for c in finish] == ["content_filter"]
    assert getattr(finish[0], "provider_specific_fields", None) == {"native_finish_reason": "SAFETY"}
    rebuilt = literllm.stream_chunk_builder(list(chunks))
    assert rebuilt.choices[0].finish_reason == "content_filter"
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == {"native_finish_reason": "SAFETY"}


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("last_part", [pytest.param({"text": "silver light."}, id="text"),
                                       pytest.param({"text": "", "thoughtSignature": "c2lnbmF0dXJl"}, id="thought_signature")])
def test_streamed_last_event_with_a_delta_keeps_googles_reason_off_the_chunk_before_the_finish(wire, last_part, is_async):
    last_event = {"content": {"role": "model", "parts": [last_part]}, "finishReason": "STOP"}
    chunks = _reason_stream(wire, dict(frames=(_text_frame("Waves fold "), _finished(last_event))), is_async)
    assert [f for c in _choices(chunks) if not c.finish_reason and (f := getattr(c, "provider_specific_fields", None))] == []
    assert [getattr(c, "provider_specific_fields", None) for c in _finish_choices(chunks)] == [{"native_finish_reason": "STOP"}]
    rebuilt = literllm.stream_chunk_builder(list(chunks))
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == {"native_finish_reason": "STOP"}


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_streamed_unspecified_finish_code_never_reaches_a_chunk_or_the_rebuilt_choice(wire, is_async):
    unspecified = {"candidates": [{"content": {"role": "model", "parts": [{"text": "silver "}]}, "finishReason": "FINISH_REASON_UNSPECIFIED", "index": 0}]}
    stopped = {"content": {"role": "model", "parts": [{"text": "light."}]}, "finishReason": "STOP"}
    chunks = _reason_stream(wire, dict(frames=(_text_frame("Waves fold "), unspecified, _finished(stopped))), is_async)
    assert [f for c in _choices(chunks) if (f := getattr(c, "provider_specific_fields", None))] == [{"native_finish_reason": "STOP"}]
    rebuilt = literllm.stream_chunk_builder(list(chunks))
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == {"native_finish_reason": "STOP"}


# ---------------------------------------------------------------- malformed finishes

MALFORMED_USAGE = {"promptTokenCount": 9098, "candidatesTokenCount": 381, "totalTokenCount": 9479}
EMPTY_MALFORMED = {"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_FUNCTION_CALL"}
OSLO = [{"role": "user", "content": "What is the weather in Oslo?"}]


def _ask_carbon(wire, candidates, usage=MALFORMED_USAGE, **extra):
    wire.reply(json={"candidates": list(candidates), "usageMetadata": dict(usage)})
    return asyncio.run(literllm.acompletion(model="gemini/gemini-4-carbon", messages=OSLO, api_key=KEY, api_base=_base(wire), **extra))


@pytest.mark.parametrize(
    "candidates",
    (
        (EMPTY_MALFORMED,),
        ({"finishReason": "MALFORMED_RESPONSE", "index": 0},),
        ({"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "MALFORMED_FUNCTION_CALL"},),
        ({"content": {"role": "model", "parts": [{"text": "Call get_weather for Oslo.", "thought": True}]}, "finishReason": "MALFORMED_FUNCTION_CALL"},),
        ({**EMPTY_MALFORMED, "index": 0}, {"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_RESPONSE", "index": 1}),
    ),
    ids=("function-call-no-parts", "response-no-content", "empty-text-part", "thoughts-only", "every-candidate"),
)
def test_gemini_malformed_finish_with_no_output_raises_a_retriable_500(wire, candidates):
    with pytest.raises(literllm.InternalServerError) as raised:
        _ask_carbon(wire, candidates)
    assert raised.value.status_code == 500
    assert f"{candidates[0]['finishReason']} and returned no output" in str(raised.value)


def test_gemini_malformed_finish_stays_a_retriable_500_whatever_token_count_google_bills(wire):
    with pytest.raises(literllm.InternalServerError) as raised:
        _ask_carbon(wire, (EMPTY_MALFORMED,), usage={"promptTokenCount": 429, "candidatesTokenCount": 403, "totalTokenCount": 832})
    assert raised.value.status_code == 500


MESSAGE_OUTPUTS = ("content", "tool_calls", "images")


@pytest.mark.parametrize(
    ("candidates", "expected"),
    (
        (({"content": {"parts": [{"text": "Oslo is 4C."}]}, "finishReason": "MALFORMED_FUNCTION_CALL"},), (("stop", "content"),)),
        (({"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Oslo"}}}]}, "finishReason": "MALFORMED_FUNCTION_CALL"},),
         (("tool_calls", "tool_calls"),)),
        (({"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]}, "finishReason": "MALFORMED_RESPONSE"},), (("stop", "images"),)),
        (({"content": {"role": "model", "parts": []}, "finishReason": "STOP"},), (("stop", None),)),
        (({"content": {"parts": [{"text": "Oslo is 4C."}]}},), (("stop", "content"),)),
        (({**EMPTY_MALFORMED, "index": 0}, {"content": {"parts": [{"text": "Oslo is 4C."}]}, "finishReason": "STOP", "index": 1}),
         (("stop", None), ("stop", "content"))),
    ),
    ids=("malformed-with-text", "malformed-with-tool-call", "malformed-with-image", "empty-stop", "no-finish-reason", "one-good-candidate"),
)
def test_gemini_reply_with_any_output_keeps_its_200_shape(wire, candidates, expected):
    response = _ask_carbon(wire, candidates)
    assert tuple(
        (c.finish_reason, next((n for n in MESSAGE_OUTPUTS if getattr(c.message, n, None)), None)) for c in response.choices
    ) == expected
    assert response.usage.completion_tokens == 381


# ---------------------------------------------------------------- image turns replayed


def _image_turn(*parts):
    return {"candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP", "index": 0}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 1290, "totalTokenCount": 1300},
            "modelVersion": "gemini-3.1-flash-image"}


def _replayed_model_parts(recorded):
    def data(part):
        inline = part.get("inline_data") or part.get("inlineData") or {}
        return part.get("text") or inline["data"]

    return [[(data(p), p.get("thoughtSignature")) for p in c["parts"]] for c in recorded.json()["contents"] if c["role"] == "model"]


def test_gemini_image_edits_replay_every_image_with_its_own_signature(wire):
    prompts = ("Draw a cat on a chair", "Make the chair blue", "Make the cat orange")
    kw = dict(model="gemini/gemini-3.1-flash-image", api_key=KEY, api_base=_base(wire))
    wire.reply(json=_image_turn({"text": "A cat on a red chair.", "thoughtSignature": "sig-text-1"},
                                {"inlineData": {"mimeType": "image/png", "data": "Y2F0LXJlZA=="}, "thoughtSignature": "sig-img-1"}))
    first = asyncio.run(literllm.acompletion(messages=[{"role": "user", "content": prompts[0]}], **kw))
    wire.reply(json=_image_turn({"inlineData": {"mimeType": "image/png", "data": "Y2F0LWJsdWU="}, "thoughtSignature": "sig-img-2"}))
    second = asyncio.run(literllm.acompletion(messages=[{"role": "user", "content": prompts[0]}, first.choices[0].message,
                                                        {"role": "user", "content": prompts[1]}], **kw))
    wire.reply(json=_image_turn({"text": "Done."}))
    asyncio.run(literllm.acompletion(messages=[{"role": "user", "content": prompts[0]}, first.choices[0].message,
                                               {"role": "user", "content": prompts[1]},
                                               json.loads(json.dumps(second.choices[0].message.model_dump())),
                                               {"role": "user", "content": prompts[2]}], **kw))
    assert _replayed_model_parts(wire.requests[-1]) == [
        [("A cat on a red chair.", "sig-text-1"), ("Y2F0LXJlZA==", "sig-img-1")],
        [("Y2F0LWJsdWU=", "sig-img-2")],
    ]


# ---------------------------------------------------------------- cached audio pricing


def _cached_audio_usage(cached_audio_tokens):
    cache = [{"modality": "TEXT", "tokenCount": 5}] + ([{"modality": "AUDIO", "tokenCount": cached_audio_tokens}] if cached_audio_tokens else [])
    return _usage({
        "promptTokenCount": 40,
        "cachedContentTokenCount": 5 + cached_audio_tokens,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 20}, {"modality": "AUDIO", "tokenCount": 20}],
        "cacheTokensDetails": cache,
        "candidatesTokenCount": 7,
        "totalTokenCount": 47,
    })


def _priced_model(monkeypatch, rates):
    monkeypatch.setitem(literllm.model_cost, "gemini/gemini-audio-standard-test-model", {"litellm_provider": "gemini", "mode": "chat", **rates})
    return "gemini/gemini-audio-standard-test-model"


def test_gemini_raw_usage_metadata_prices_cached_audio_at_its_standard_rate(monkeypatch):
    rates = {"input_cost_per_token": 2e-6, "input_cost_per_audio_token": 6e-6, "cache_read_input_token_cost": 8e-7, "cache_read_input_audio_token_cost": 5e-7}
    model = _priced_model(monkeypatch, rates)
    prompt_cost, _ = literllm.cost_per_token(model=model, usage_object=_cached_audio_usage(5))
    assert prompt_cost == pytest.approx(15 * 2e-6 + 15 * 6e-6 + 5 * 8e-7 + 5 * 5e-7)


def test_gemini_usage_totals_are_subtracted_once_and_audio_cache_rate_matches_audio_rate(monkeypatch):
    rates = {"input_cost_per_token": 2e-6, "input_cost_per_audio_token": 6e-6, "cache_read_input_token_cost": 8e-7, "cache_read_input_audio_token_cost": 6e-6}
    model = _priced_model(monkeypatch, rates)
    cached, uncached = _cached_audio_usage(5), _cached_audio_usage(0)
    assert cached.prompt_tokens_details.text_tokens == 20
    assert cached.prompt_tokens_details.audio_tokens == 20
    details = cached.prompt_tokens_details.cached_tokens_details
    assert (details if isinstance(details, dict) else details.model_dump(exclude_none=True)) == {"text_tokens": 5, "audio_tokens": 5}
    assert literllm.cost_per_token(model=model, usage_object=cached)[0] == pytest.approx(literllm.cost_per_token(model=model, usage_object=uncached)[0])


# ---------------------------------------------------------------- the request's enum budget

GEMINI_MAX_ENUM_BYTES = 2000
TEN_CHARACTER_CONSTS_IN_BUDGET = GEMINI_MAX_ENUM_BYTES // 10
TEN_DIGIT_VALUES_IN_BUDGET = GEMINI_MAX_ENUM_BYTES // 10


def _const_properties(numbers):
    return {f"tag{n}": {"type": "string", "const": f"tag-{n:06d}"} for n in numbers}


def _tool(name, properties):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}}


def _tools_through_chat(tools):
    return _body("gemini-4-argon", {"tools": tools})["tools"]


def _integer_enum_tool(name, count):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {"level": {"type": "integer", "enum": [10**9 + n for n in range(count)]}}, "required": ["level"]}}}


@pytest.mark.parametrize(("const_count", "pinned"), [(TEN_CHARACTER_CONSTS_IN_BUDGET, True), (TEN_CHARACTER_CONSTS_IN_BUDGET + 1, False)],
                         ids=["at-budget", "over-budget"])
def test_gemini_tools_send_consts_unpinned_once_the_request_enums_pass_the_enum_budget(const_count, pinned):
    half = const_count // 2
    declarations = _tools_through_chat([_tool("first", _const_properties(range(half))), _tool("second", _const_properties(range(half, const_count)))])[0]["function_declarations"]
    sent = {k: v for d in declarations for k, v in d["parameters"]["properties"].items()}
    assert sent == {f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} if pinned else {"type": "string"} for n in range(const_count)}


@pytest.mark.parametrize(("const_count", "pinned"), [(TEN_CHARACTER_CONSTS_IN_BUDGET, True), (TEN_CHARACTER_CONSTS_IN_BUDGET + 1, False)],
                         ids=["at-budget", "over-budget"])
def test_gemini_response_json_schema_keeps_consts_as_sent_once_its_enums_pass_the_enum_budget(const_count, pinned):
    schema = {"type": "object", "properties": _const_properties(range(const_count))}
    config = _config("gemini-4-argon", {"response_format": {"type": "json_schema", "json_schema": {"name": "tags", "schema": schema}}})
    assert config["response_json_schema"]["properties"] == (
        {f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} for n in range(const_count)} if pinned else schema["properties"])


@pytest.mark.parametrize(("const_count", "pinned"), [(TEN_CHARACTER_CONSTS_IN_BUDGET, True), (TEN_CHARACTER_CONSTS_IN_BUDGET + 1, False)],
                         ids=["at-budget", "over-budget"])
def test_gemini_sends_consts_unpinned_once_tools_and_response_format_pass_the_enum_budget_together(const_count, pinned):
    half = const_count // 2
    response_properties = _const_properties(range(half, const_count))
    body = _body("gemini-4-argon", {
        "tools": [_tool("record", _const_properties(range(half)))],
        "response_format": {"type": "json_schema", "json_schema": {"name": "tags", "schema": {"type": "object", "properties": response_properties}}},
    })
    assert body["tools"][0]["function_declarations"][0]["parameters"]["properties"] == {
        f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} if pinned else {"type": "string"} for n in range(half)}
    assert body["generationConfig"]["response_json_schema"]["properties"] == (
        {f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} for n in range(half, const_count)} if pinned else response_properties)


def test_gemini_tools_keep_integer_enums_that_fit_when_const_pins_pass_the_enum_budget():
    tool = _tool("set_priority", {**_const_properties(range(TEN_CHARACTER_CONSTS_IN_BUDGET)), "level": {"type": "integer", "enum": [1, 2, 5]}})
    sent = _body("gemini-3.8-flash", {"tools": [tool]})["tools"][0]["function_declarations"][0]["parameters"]["properties"]
    assert sent["level"] == {"type": "integer", "enum": ["1", "2", "5"]}
    assert sent["tag0"] == {"type": "string"}


@pytest.mark.parametrize(
    ("value_counts", "integer_enums_sent"),
    [
        ((TEN_DIGIT_VALUES_IN_BUDGET,), True),
        ((TEN_DIGIT_VALUES_IN_BUDGET + 1,), False),
        ((TEN_DIGIT_VALUES_IN_BUDGET // 2, TEN_DIGIT_VALUES_IN_BUDGET - TEN_DIGIT_VALUES_IN_BUDGET // 2), True),
        ((TEN_DIGIT_VALUES_IN_BUDGET // 2, TEN_DIGIT_VALUES_IN_BUDGET - TEN_DIGIT_VALUES_IN_BUDGET // 2 + 1), False),
    ],
    ids=["one-tool-at-budget", "one-tool-over-budget", "two-tools-at-budget", "two-tools-over-budget"],
)
def test_gemini_tool_mapping_drops_every_integer_enum_when_the_request_exceeds_the_enum_budget(value_counts, integer_enums_sent):
    body = _body("gemini-3.8-flash", {"tools": [_integer_enum_tool(f"tool_{i}", c) for i, c in enumerate(value_counts)]})
    levels = [d["parameters"]["properties"]["level"] for d in body["tools"][0]["function_declarations"]]
    assert levels == [{"type": "integer", "enum": [str(10**9 + n) for n in range(c)]} if integer_enums_sent else {"type": "integer"} for c in value_counts]


def test_gemini_tool_mapping_counts_string_enums_toward_the_enum_budget():
    names = [f"name{n:06d}" for n in range(GEMINI_MAX_ENUM_BYTES // 10)]
    tool = {"type": "function", "function": {"name": "set_priority", "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "enum": names}, "level": {"type": "integer", "enum": [1, 2, 5]}}}}}
    sent = _body("gemini-3.8-flash", {"tools": [tool]})["tools"][0]["function_declarations"][0]["parameters"]["properties"]
    assert sent["level"] == {"type": "integer"}
    assert sent["name"]["enum"] == names


@pytest.mark.parametrize(("value_count", "expected_level"), [
    (TEN_DIGIT_VALUES_IN_BUDGET, {"type": "integer", "enum": [str(10**9 + n) for n in range(TEN_DIGIT_VALUES_IN_BUDGET)]}),
    (TEN_DIGIT_VALUES_IN_BUDGET + 1, {"type": "integer"}),
])
def test_gemini_response_schema_drops_integer_enums_past_the_enum_budget(value_count, expected_level):
    config = _schema_budget({"type": "json_schema", "json_schema": {"name": "task", "schema": {
        "type": "object", "properties": {"level": {"type": "integer", "enum": [10**9 + n for n in range(value_count)]}}}}}, "gemini-flash-latest")
    assert config["response_schema"]["properties"]["level"] == expected_level


def _schema_budget(response_format, model):
    return gemini._with_enums_that_fit(model, {"response_format": response_format}, {})[1]


@pytest.mark.parametrize(("const", "pinned"), [("a" * GEMINI_MAX_ENUM_BYTES, True), ("账" * (GEMINI_MAX_ENUM_BYTES // 3 + 1), False)],
                         ids=["ascii-at-budget", "multibyte-over-budget"])
def test_gemini_tools_measure_the_enum_budget_in_utf8_bytes(const, pinned):
    declarations = _tools_through_chat([_tool("record", {"source": {"type": "string", "const": const}})])[0]["function_declarations"]
    assert declarations[0]["parameters"]["properties"]["source"] == ({"type": "string", "enum": [const]} if pinned else {"type": "string"})


def test_custom_api_base():
    assert gemini._url("my-custom-proxy-base", "gemini-1.5-pro", "") == "my-custom-proxy-base/models/gemini-1.5-pro:"


# ---------------------------------------------------------------- image_generation

GEMINI_3_IMAGE_SIZE_MAPPINGS = (
    ("512x512", "1:1", "512"),
    ("1024x1024", "1:1", "1K"),
    ("2048x2048", "1:1", "2K"),
    ("4096x4096", "1:1", "4K"),
    ("256x1024", "1:4", "512"),
    ("512x2048", "1:4", "1K"),
    ("1024x4096", "1:4", "2K"),
    ("2048x8192", "1:4", "4K"),
    ("192x1536", "1:8", "512"),
    ("384x3072", "1:8", "1K"),
    ("768x6144", "1:8", "2K"),
    ("1536x12288", "1:8", "4K"),
    ("424x632", "2:3", "512"),
    ("848x1264", "2:3", "1K"),
    ("1696x2528", "2:3", "2K"),
    ("3392x5056", "2:3", "4K"),
    ("632x424", "3:2", "512"),
    ("1264x848", "3:2", "1K"),
    ("2528x1696", "3:2", "2K"),
    ("5056x3392", "3:2", "4K"),
    ("448x600", "3:4", "512"),
    ("896x1200", "3:4", "1K"),
    ("1792x2400", "3:4", "2K"),
    ("3584x4800", "3:4", "4K"),
    ("1024x256", "4:1", "512"),
    ("2048x512", "4:1", "1K"),
    ("4096x1024", "4:1", "2K"),
    ("8192x2048", "4:1", "4K"),
    ("600x448", "4:3", "512"),
    ("1200x896", "4:3", "1K"),
    ("2400x1792", "4:3", "2K"),
    ("4800x3584", "4:3", "4K"),
    ("464x576", "4:5", "512"),
    ("928x1152", "4:5", "1K"),
    ("1856x2304", "4:5", "2K"),
    ("3712x4608", "4:5", "4K"),
    ("576x464", "5:4", "512"),
    ("1152x928", "5:4", "1K"),
    ("2304x1856", "5:4", "2K"),
    ("4608x3712", "5:4", "4K"),
    ("1536x192", "8:1", "512"),
    ("3072x384", "8:1", "1K"),
    ("6144x768", "8:1", "2K"),
    ("12288x1536", "8:1", "4K"),
    ("384x688", "9:16", "512"),
    ("768x1376", "9:16", "1K"),
    ("1536x2752", "9:16", "2K"),
    ("3072x5504", "9:16", "4K"),
    ("688x384", "16:9", "512"),
    ("1376x768", "16:9", "1K"),
    ("2752x1536", "16:9", "2K"),
    ("5504x3072", "16:9", "4K"),
    ("792x336", "21:9", "512"),
    ("1584x672", "21:9", "1K"),
    ("3168x1344", "21:9", "2K"),
    ("6336x2688", "21:9", "4K"),
)

IMAGE_REPLY = {"candidates": [{"content": {"parts": [{"inlineData": {"data": "test_base64_image_data"}}]}}]}


def _image_call(wire, model, reply=IMAGE_REPLY, **kwargs):
    wire.reply(json=reply)
    response = literllm.image_generation(model=model, prompt="Generate a simple test image", api_key=KEY, api_base=_base(wire), **kwargs)
    return response, wire.requests[-1]


@pytest.mark.parametrize("model_name", ["gemini/gemini-2.5-flash-image", "gemini/gemini-2.0-flash-preview-image-generation", "gemini/gemini-3-pro-image-preview"])
def test_gemini_flash_image_preview_models(wire, model_name):
    response, sent = _image_call(wire, model_name)
    assert response.data and len(response.data) > 0
    assert len(wire.requests) == 1
    assert sent.path.endswith(":generateContent")
    assert model_name.split("/", 1)[1] in sent.path
    body = sent.json()
    assert "parts" in body["contents"][0]
    assert body["generationConfig"]["response_modalities"] == ["IMAGE", "TEXT"]


@pytest.mark.parametrize("model, kwargs, expected_image_config", [
    ("gemini/gemini-3-pro-image-preview", {"imageConfig": {"aspectRatio": "16:9", "imageSize": "512px"}}, {"aspectRatio": "16:9", "imageSize": "512px"}),
    ("gemini/gemini-2.5-flash-image", {"size": "2048x2048"}, {"aspectRatio": "1:1"}),
])
def test_gemini_image_generation_forwards_image_config(wire, model, kwargs, expected_image_config):
    _, sent = _image_call(wire, model, **kwargs)
    assert sent.json()["generationConfig"]["imageConfig"] == expected_image_config


def test_gemini_image_generation_image_config_takes_precedence_over_size(wire):
    explicit = {"aspectRatio": "16:9", "imageSize": "2K"}
    _, sent = _image_call(wire, "gemini/gemini-3-pro-image-preview", imageConfig=explicit, size="768x1376")
    assert sent.json()["generationConfig"]["imageConfig"] == explicit


def test_gemini_image_generation_ignores_non_dict_image_config(wire):
    _, sent = _image_call(wire, "gemini/gemini-3-pro-image-preview", size="768x1376", imageConfig="not-a-dict")
    assert sent.json()["generationConfig"]["imageConfig"] == {"aspectRatio": "9:16", "imageSize": "1K"}


@pytest.mark.parametrize("size, expected_aspect_ratio, expected_image_size", GEMINI_3_IMAGE_SIZE_MAPPINGS)
def test_gemini_image_generation_openai_size_maps_to_google_table(size, expected_aspect_ratio, expected_image_size):
    assert gemini._size_to_image_config(size, "gemini-3.1-flash-image") == {"aspectRatio": expected_aspect_ratio, "imageSize": expected_image_size}


@pytest.mark.parametrize("size, expected_aspect_ratio, expected_image_size", [
    ("1000x1800", "9:16", "1K"), ("1800x1000", "16:9", "1K"), ("3000x3000", "1:1", "2K"),
    ("500x500", "1:1", "512"), ("1280x896", "4:3", "1K"), ("896x1280", "3:4", "1K"),
])
def test_gemini_image_generation_openai_size_snaps_to_nearest_option(size, expected_aspect_ratio, expected_image_size):
    assert gemini._size_to_image_config(size, "gemini-3.1-flash-image") == {"aspectRatio": expected_aspect_ratio, "imageSize": expected_image_size}


@pytest.mark.parametrize("size", ["auto", "invalid", "0x1024", "1024x0"])
def test_gemini_image_generation_openai_size_auto_uses_google_defaults(size):
    assert gemini._size_to_image_config(size, "gemini-3-pro-image-preview") is None


def test_gemini_imagen_models_use_predict_endpoint(wire):
    response, sent = _image_call(wire, "gemini/imagen-3.0-generate-001", reply={"predictions": [{"bytesBase64Encoded": "test_base64_image_data"}]}, size="1280x896")
    assert response.data
    assert len(wire.requests) == 1
    assert sent.path.endswith("imagen-3.0-generate-001:predict")
    body = sent.json()
    assert "instances" in body
    assert body["parameters"]["aspectRatio"] == "4:3"
    assert body["parameters"]["imageSize"] == "1K"
    assert "imageConfig" not in body["parameters"]


TOOL_AGENT_ARGS = {
    "messages": [{"content": "You are a helpful assistant.", "role": "system"}, {"content": "Hello", "role": "user"}],
    "max_completion_tokens": 1000,
    "temperature": 0.0,
}


def _agent_tool(state_messages, callbacks):
    return {"type": "function", "function": {"name": "test_agent", "description": "This tool helps find relevant help content", "parameters": {
        "properties": {
            "state": {"properties": {"messages": state_messages, "conversation_id": {"type": "string"}}, "required": ["messages", "conversation_id"], "type": "object"},
            "config": {"description": "Configuration for a Runnable.", "properties": {
                "tags": {"items": {"type": "string"}, "type": "array"}, "metadata": {"type": "object"}, "callbacks": callbacks,
                "run_name": {"type": "string"}, "max_concurrency": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "recursion_limit": {"type": "integer"}, "configurable": {"type": "object"},
                "run_id": {"anyOf": [{"format": "uuid", "type": "string"}, {"type": "null"}]}}, "type": "object"},
            "kwargs": {"default": None, "type": "object"},
        },
        "required": ["state", "config"], "type": "object"}}}


def _callbacks_schema(wire, tool):
    wire.reply(json={"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello!"}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}})
    literllm.completion(model="gemini/gemini-3-flash-preview", tools=[tool], api_key=KEY, api_base=_base(wire), **TOOL_AGENT_ARGS)
    decl = wire.requests[-1].json()["tools"][0]["function_declarations"][0]
    return decl["parameters"]["properties"]["config"]["properties"]["callbacks"]


def test_gemini_tool_calling_working_demo(wire):
    schema = _callbacks_schema(wire, _agent_tool({"items": {"type": "object"}, "type": "array"}, {"anyOf": [{"type": "array"}, {"type": "object"}, {"type": "null"}]}))
    branches = [b for b in schema["anyOf"] if b.get("type", "").lower() == "array"]
    assert branches
    assert all(b.get("items") for b in branches)


def test_gemini_tool_calling_not_working(wire):
    schema = _callbacks_schema(wire, _agent_tool({"items": {}, "type": "array"}, {"anyOf": [{"items": {}, "type": "array"}, {}, {"type": "null"}]}))
    branches = [b for b in schema["anyOf"] if b.get("type", "").lower() == "array"]
    assert branches
    assert all(b.get("items") for b in branches)


# ---------------------------------------------------------------- media_resolution and video_metadata

PNG_1X1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def _image_message(detail=None):
    image_url = {"url": PNG_1X1} if detail is None else {"url": PNG_1X1, "detail": detail}
    return [{"role": "user", "content": [{"type": "image_url", "image_url": image_url}]}]


def _part_with(contents, key):
    return next(p for p in contents[0]["parts"] if key in p)


def _file_message(file):
    return [{"role": "user", "content": [{"type": "text", "text": "Analyze this video"}, {"type": "file", "file": file}]}]


def test_media_resolution_from_detail_parameter():
    part = _part_with(gemini.convert_messages(_image_message("high"), "gemini-3-pro-preview"), "inline_data")
    assert part["media_resolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}
    assert "media_resolution" not in part["inline_data"]
    assert "media_resolution" not in _part_with(gemini.convert_messages(_image_message("auto"), "gemini-3-pro-preview"), "inline_data")


def test_media_resolution_low_detail():
    part = _part_with(gemini.convert_messages(_image_message("low"), "gemini-3-pro-preview"), "inline_data")
    assert part["media_resolution"] == {"level": "MEDIA_RESOLUTION_LOW"}


def test_media_resolution_auto_detail():
    for detail in ("auto", None):
        assert "media_resolution" not in _part_with(gemini.convert_messages(_image_message(detail), "gemini-3-pro-preview"), "inline_data")


def test_media_resolution_per_part():
    contents = gemini.convert_messages(
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": PNG_1X1, "detail": "low"}},
            {"type": "text", "text": "Compare these images"},
            {"type": "image_url", "image_url": {"url": PNG_1X1, "detail": "high"}},
        ]}],
        "gemini-3-pro-preview",
    )
    assert len(contents) == 1 and len(contents[0]["parts"]) == 3
    assert contents[0]["parts"][0]["media_resolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert contents[0]["parts"][2]["media_resolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}


def test_media_resolution_only_for_gemini_3_models():
    part = _part_with(gemini.convert_messages(_image_message("high"), "gemini-2.5-pro"), "inline_data")
    assert "media_resolution" not in part and "mediaResolution" not in part


def test_file_object_detail_parameter():
    contents = gemini.convert_messages(
        [{"role": "user", "content": [{"type": "text", "text": "What's in this video?"},
                                      {"type": "file", "file": {"file_id": "https://example.com/video.mp4", "format": "video/mp4", "detail": "low"}}]}],
        "gemini-3-pro-preview",
    )
    assert len(contents) == 1 and len(contents[0]["parts"]) == 2
    assert _part_with(contents, "file_data")["media_resolution"] == {"level": "MEDIA_RESOLUTION_LOW"}


def test_video_metadata_fps():
    contents = gemini.convert_messages(_file_message({"file_id": "gs://bucket/video.mp4", "format": "video/mp4", "video_metadata": {"fps": 5}}), "gemini-3-pro-preview")
    assert _part_with(contents, "file_data")["video_metadata"]["fps"] == 5


def test_video_metadata_complete():
    contents = gemini.convert_messages(
        _file_message({"file_id": "gs://bucket/video.mp4", "format": "video/mp4", "video_metadata": {"start_offset": "10s", "end_offset": "60s", "fps": 5}}),
        "gemini-3-pro-preview",
    )
    vm = _part_with(contents, "file_data")["video_metadata"]
    assert (vm["startOffset"], vm["endOffset"], vm["fps"]) == ("10s", "60s", 5)


def test_detail_and_video_metadata_combined():
    contents = gemini.convert_messages(
        _file_message({"file_id": "https://example.com/video.mp4", "format": "video/mp4", "detail": "high", "video_metadata": {"fps": 10}}),
        "gemini-3-pro-preview",
    )
    part = _part_with(contents, "file_data")
    assert part["media_resolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}
    assert part["video_metadata"]["fps"] == 10


def test_new_detail_levels():
    for detail, level in (("low", "LOW"), ("medium", "MEDIUM"), ("high", "HIGH"), ("ultra_high", "ULTRA_HIGH")):
        contents = gemini.convert_messages(
            [{"role": "user", "content": [{"type": "file", "file": {"file_id": "https://example.com/video.mp4", "format": "video/mp4", "detail": detail}}]}],
            "gemini-3-pro-preview",
        )
        assert _part_with(contents, "file_data")["media_resolution"] == {"level": f"MEDIA_RESOLUTION_{level}"}


def test_video_metadata_supported_for_all_gemini_models():
    messages = [{"role": "user", "content": [{"type": "file", "file": {
        "file_id": "https://example.com/video.mp4", "format": "video/mp4", "detail": "high", "video_metadata": {"fps": 5}}}]}]
    for model in ("gemini-1.5-pro", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-pro-preview"):
        assert _part_with(gemini.convert_messages(messages, model), "file_data")["video_metadata"]["fps"] == 5
    assert "media_resolution" in _part_with(gemini.convert_messages(messages, "gemini-3-pro-preview"), "file_data")
    for model in ("gemini-1.5-pro", "gemini-2.5-flash", "gemini-2.5-pro"):
        assert "media_resolution" not in _part_with(gemini.convert_messages(messages, model), "file_data")


# ---------------------------------------------------------------- server-side search billing

SHELL_CALL_PART = {"functionCall": {"name": "shell", "args": {"command": "echo 1.2.3"}}, "thoughtSignature": "c2ln"}


def _search_call_parts(call_id, queries):
    return (
        {"toolCall": {"toolType": "GOOGLE_SEARCH_WEB", "args": {"queries": list(queries)}, "id": call_id}, "thoughtSignature": f"sig-{call_id}"},
        {"toolResponse": {"toolType": "GOOGLE_SEARCH_WEB", "response": {}, "id": call_id}},
    )


def _searched_turn(parts, grounding):
    candidate = {"content": {"role": "model", "parts": [*parts, SHELL_CALL_PART]}, "finishReason": "STOP", "index": 0}
    if grounding is not None:
        candidate["groundingMetadata"] = grounding
    return {"candidates": [candidate], "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 9, "totalTokenCount": 39},
            "responseId": "searched-response-1"}


def test_gemini_bills_server_side_search_tool_calls_like_grounded_searches():
    queries = ("litellm latest release", "litellm pypi version", "litellm github releases")
    tool_call_parts = (
        *_search_call_parts("call_1", ["litellm latest release", "litellm pypi version"]),
        {"toolCall": {"toolType": "URL_CONTEXT", "args": {"urls": ["https://docs.litellm.ai"]}, "id": "call_url"}},
        {"toolCall": {"toolType": "GOOGLE_MAPS", "args": {"queries": ["coffee near the litellm office"]}, "id": "call_maps"}},
        *_search_call_parts("call_2", ["litellm pypi version", "", "litellm github releases"]),
    )
    turns = (_searched_turn(tool_call_parts, None), _searched_turn((), {"webSearchQueries": list(queries)}), _searched_turn((), None))
    tool_call_cost, grounded_cost, unsearched_cost = (
        literllm.completion_cost(_response(turn, "gemini/gemini-3-flash-preview")) for turn in turns
    )
    assert tool_call_cost == pytest.approx(grounded_cost)
    assert tool_call_cost > unsearched_cost


# ---------------------------------------------------------------- via core hooks


@pytest.mark.parametrize("param", ["temperature", "top_p"])
def test_get_optional_params_raises_a_400_naming_drop_params_for_a_flagged_gemini_model(wire, param, monkeypatch):
    monkeypatch.setitem(literllm.model_cost, "gemini/gemini-zeta-9", {"litellm_provider": "gemini", "supports_sampling_params": False})
    with pytest.raises(literllm.UnsupportedParamsError, match="drop_params") as excinfo:
        literllm.completion(model="gemini/gemini-zeta-9", messages=USER, api_key=KEY, api_base=_base(wire), **{param: 0.3})
    assert excinfo.value.status_code == 400
    assert param in str(excinfo.value)
    assert wire.requests == []


def test_gemini_streamed_image_keeps_its_signature_through_the_rebuilt_message(wire):
    wire.reply(sse=[json.dumps(_image_turn({"text": "A cat on a red chair.", "thoughtSignature": "sig-text"})),
                    json.dumps(_image_turn({"inlineData": {"mimeType": "image/png", "data": "Y2F0LXJlZA=="}, "thoughtSignature": "sig-img"}))])
    kw = dict(model="gemini/gemini-3.1-flash-image", api_key=KEY, api_base=_base(wire))

    async def run():
        return await _collect(await literllm.acompletion(messages=[{"role": "user", "content": "Draw a cat on a chair"}], stream=True, **kw))

    chunks = asyncio.run(run())
    streamed = [i for c in chunks if c.choices for i in (getattr(c.choices[0].delta, "images", None) or ())]
    rebuilt = literllm.stream_chunk_builder(chunks)
    wire.reply(json=_image_turn({"text": "Done."}))
    asyncio.run(literllm.acompletion(messages=[{"role": "user", "content": "Draw a cat on a chair"},
                                               json.loads(json.dumps(rebuilt.choices[0].message.model_dump())),
                                               {"role": "user", "content": "Make the chair blue"}], **kw))
    assert [i.get("provider_specific_fields") for i in streamed] == [{"thought_signature": "sig-img"}]
    assert _replayed_model_parts(wire.requests[-1]) == [[("A cat on a red chair.", "sig-text"), ("Y2F0LXJlZA==", "sig-img")]]


class _FailureCapture(literllm.CustomLogger):
    def __init__(self):
        self.failures = []

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.failures.append(kwargs["standard_logging_object"])


def test_gemini_malformed_finish_with_no_output_bills_the_tokens_on_the_failure_log(wire, monkeypatch):
    capture = _FailureCapture()
    monkeypatch.setattr(literllm, "callbacks", [capture])
    with pytest.raises(literllm.InternalServerError):
        _ask_carbon(wire, (EMPTY_MALFORMED,))
    assert len(capture.failures) == 1
    assert capture.failures[0]["completion_tokens"] == 381
    assert capture.failures[0]["prompt_tokens"] == 9098
    assert capture.failures[0]["response_cost"] > 0


def test_vertex_ai_service_tier_streaming(wire):
    wire.reply(sse=[json.dumps({"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}),
                    json.dumps({"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}})],
               headers={"x-gemini-service-tier": "FLEX"})
    chunks = list(literllm.completion(model="gemini/gemini-2.5-flash", messages=USER, stream=True, api_key=KEY, api_base=_base(wire)))
    assert [getattr(c, "service_tier", None) for c in chunks if getattr(c, "service_tier", None)][-1] == "flex"


def test_vertex_ai_service_tier_non_streaming(wire):
    wire.reply(json={"candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 100, "totalTokenCount": 150}},
               headers={"x-gemini-service-tier": "FLEX"})
    assert literllm.completion(model="gemini/gemini-pro", messages=USER, api_key=KEY, api_base=_base(wire)).service_tier == "flex"


@pytest.mark.parametrize(("header_tier", "served_tier"), [("priority", "priority"), ("STANDARD", "default")])
def test_ai_studio_service_tier_header_outranks_traffic_type(wire, header_tier, served_tier):
    wire.reply(json={"candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2, "trafficType": "ON_DEMAND_FLEX"}},
               headers={"x-gemini-service-tier": header_tier})
    response = literllm.completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "Hello"}],
                                   service_tier="auto", api_key=KEY, api_base=_base(wire))
    assert getattr(response, "service_tier", None) == served_tier


class _DropAfter:
    """Lines of an SSE stream that drop the connection after the last one."""

    def __init__(self, lines):
        self._lines = iter(lines)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._lines)
        except StopIteration:
            raise literllm.APIConnectionError(message="connection dropped", llm_provider="gemini", model="gemini-3.1-flash-image") from None

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._lines)
        except StopIteration:
            raise literllm.APIConnectionError(message="connection dropped", llm_provider="gemini", model="gemini-3.1-flash-image") from None


@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
def test_gemini_image_generation_stream_dropped_after_thought_image_sends_it_before_failing(sync):
    from literllm import _callbacks
    from literllm._stream import AsyncStream, SyncStream

    lines = [f"data: {json.dumps({'candidates': [{'content': {'role': 'model', 'parts': [p]}, 'index': 0}]})}" for p in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS]
    call = _callbacks.Call("completion", "gemini/gemini-3.1-flash-image", WINDOW, None)
    call.bind("gemini", "gemini-3.1-flash-image", {"stream": True})
    parser = gemini.ChatStream("gemini-3.1-flash-image")
    from datetime import datetime

    chunks, error = [], None
    if sync:
        try:
            for chunk in SyncStream(_DropAfter(lines), parser, call, datetime.now()):
                chunks.append(chunk)
        except literllm.APIError as e:
            error = e
    else:
        async def run():
            out = []
            try:
                async for chunk in AsyncStream(_DropAfter(lines), parser, call, datetime.now()):
                    out.append(chunk)
            except literllm.APIError as e:
                return out, e
            return out, None

        chunks, error = asyncio.run(run())
    assert error is not None and "connection dropped" in str(error)
    assert _streamed_images(chunks) == [[GEMINI_LAST_THOUGHT_IMAGE]]


def test_gemini_3_requests_go_to_v1alpha_without_an_api_base():
    # litellm's _get_gemini_url: the upstream tests mock https://generativelanguage.googleapis.com/v1alpha/models/gemini-3-flash-preview.
    req = gemini.chat_request("gemini-3-flash-preview", USER, {}, api_key=KEY, api_base=gemini.DEFAULT_API_BASE, stream=False)
    assert req.url == "https://generativelanguage.googleapis.com/v1alpha/models/gemini-3-flash-preview:generateContent"
    req = gemini.chat_request("gemini-2.5-flash", USER, {}, api_key=KEY, api_base=gemini.DEFAULT_API_BASE, stream=False)
    assert req.url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"


# ---- Corrections after the triage audit: tests first recorded not applicable.


def _generate_content_body() -> dict:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "hi"}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 7,
            "totalTokenCount": 12,
        },
    }


def test_served_model_version_reaches_assembled_stream_through_custom_stream_wrapper(wire):
    served_model = "gemini-3.8-flash-001"
    wire.reply(sse=[json.dumps({**_generate_content_body(), "modelVersion": served_model}) for _ in range(3)])

    chunks = list(
        literllm.completion(
            model="gemini/gemini-3.8-flash",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-key",
            api_base=wire.url + "/v1beta",
            stream=True,
        )
    )

    assert len(chunks) >= 3
    for chunk in chunks[:-1]:
        assert chunk._hidden_params["provider_response_model"] == served_model
    assembled = literllm.stream_chunk_builder(chunks=list(chunks), messages=[{"role": "user", "content": "hi"}])
    assert assembled._hidden_params["provider_response_model"] == served_model
