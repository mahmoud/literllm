"""litellm's ``transform_gemini_image_usage`` is literllm's ``image_usage``; its dict carries the
chat-style detail keys litellm's ``ImageResponse`` dumps, so the chat-style details are
compared without their ``None`` entries."""

import pytest

import literllm
from literllm.providers.gemini import _usage_fields, image_usage
from literllm.types import ModelResponse, Usage

PROMPT_DETAILS = [{"modality": "TEXT", "tokenCount": 30}, {"modality": "IMAGE", "tokenCount": 5}]


def _set(d):
    return None if d is None else {k: v for k, v in d.items() if v is not None}


@pytest.mark.parametrize(
    "cached_fields",
    [{}, {"cachedContentTokenCount": None}, {"cachedContentTokenCount": 0}, {"cachedContentTokenCount": 6}],
)
def test_null_cached_content_count_matches_absent(cached_fields):
    usage = image_usage(
        {"promptTokenCount": 35, "candidatesTokenCount": 4, "totalTokenCount": 39, "promptTokensDetails": PROMPT_DETAILS, **cached_fields}
    )
    assert usage["input_tokens_details"] == {
        "text_tokens": 30,
        "image_tokens": 5,
        "cached_tokens": cached_fields.get("cachedContentTokenCount") or 0,
        "cached_tokens_details": None,
    }
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (35, 4, 39)


@pytest.mark.parametrize("provider", ["gemini"])
@pytest.mark.parametrize("cached_tokens", [0, 600])
@pytest.mark.parametrize("cache_breakdown", [False, True])
def test_image_generation_cached_usage_cost_matches_chat(provider, cached_tokens, cache_breakdown):
    metadata = {
        "promptTokenCount": 1000,
        "candidatesTokenCount": 100,
        "totalTokenCount": 1100,
        "cachedContentTokenCount": cached_tokens,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 800}, {"modality": "IMAGE", "tokenCount": 200}],
        "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 100}],
        **(
            {"cacheTokensDetails": [{"modality": "TEXT", "tokenCount": cached_tokens * 5 // 6}, {"modality": "IMAGE", "tokenCount": cached_tokens // 6}]}
            if cache_breakdown
            else {}
        ),
    }
    model = f"{provider}/gemini-3.1-flash-lite-image"
    image_response = literllm.ImageResponse(usage=image_usage(metadata), model=model)
    chat_response = ModelResponse(model=model, usage=Usage(**_usage_fields({"usageMetadata": metadata})))
    assert literllm.completion_cost(image_response) == pytest.approx(literllm.completion_cost(chat_response))


@pytest.mark.parametrize(
    ("candidates_details", "expected_output_details"),
    [
        ({"candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}]}, {"image_tokens": 1120, "text_tokens": 596}),
        ({"candidates_tokens_details": [{"modality": "TEXT", "token_count": 16}]}, {"image_tokens": 0, "text_tokens": 1716}),
    ],
)
def test_transform_gemini_image_usage_reports_image_and_chat_style_counts(candidates_details, expected_output_details):
    usage = image_usage(
        {"promptTokenCount": 35, "candidatesTokenCount": 1716, "totalTokenCount": 1751, "promptTokensDetails": PROMPT_DETAILS, **candidates_details}
    )
    details = {"image_tokens": 5, "text_tokens": 30, "cached_tokens": 0, "cached_tokens_details": None}
    assert usage["input_tokens"] == 35
    assert usage["input_tokens_details"] == details
    assert usage["output_tokens"] == 1716
    assert usage["total_tokens"] == 1751
    assert usage["prompt_tokens"] == 35
    assert _set(usage["prompt_tokens_details"]) == _set(details)
    assert usage["completion_tokens"] == 1716
    assert _set(usage["completion_tokens_details"]) == expected_output_details
    assert usage["output_tokens_details"] == expected_output_details


def test_transform_gemini_image_usage_adds_exclusive_thoughts_to_output_tokens():
    usage = image_usage(
        {"promptTokenCount": 12, "candidatesTokenCount": 1300, "thoughtsTokenCount": 40, "totalTokenCount": 1352,
         "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 10}, {"modality": "IMAGE", "tokenCount": 1290}]}
    )
    assert usage["output_tokens"] == 1340
    assert usage["completion_tokens"] == 1340
    assert _set(usage["completion_tokens_details"]) == {"text_tokens": 10, "image_tokens": 1290, "reasoning_tokens": 40}
    assert usage["output_tokens_details"] == _set(usage["completion_tokens_details"])


def test_transform_gemini_image_usage_does_not_double_count_inclusive_thoughts():
    usage = image_usage(
        {"promptTokenCount": 12, "candidatesTokenCount": 1300, "thoughtsTokenCount": 40, "totalTokenCount": 1312,
         "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 10}, {"modality": "IMAGE", "tokenCount": 1250}]}
    )
    assert usage["output_tokens"] == 1300
    assert usage["completion_tokens"] == 1300
    assert _set(usage["completion_tokens_details"]) == {"text_tokens": 10, "image_tokens": 1250, "reasoning_tokens": 40}
    assert usage["output_tokens_details"] == _set(usage["completion_tokens_details"])


@pytest.mark.parametrize("thoughts", [0, 40])
def test_transform_gemini_image_usage_preserves_unspecified_output_modality(thoughts):
    usage = image_usage(
        {"promptTokenCount": 12, "candidatesTokenCount": 1300, "thoughtsTokenCount": thoughts, "totalTokenCount": 1312 + thoughts}
    )
    assert usage["output_tokens"] == 1300 + thoughts
    assert _set(usage["completion_tokens_details"]) == {"reasoning_tokens": thoughts}
    assert usage["output_tokens_details"] == _set(usage["completion_tokens_details"])


@pytest.mark.parametrize("count_field", ["promptTokenCount", "totalTokenCount", "cachedContentTokenCount"])
def test_transform_gemini_image_usage_rejects_a_count_that_is_not_a_number(count_field):
    # litellm raises pydantic's ValidationError, a ValueError.
    with pytest.raises(ValueError):
        image_usage({"promptTokenCount": 35, "candidatesTokenCount": 4, "totalTokenCount": 39, count_field: "many"})
