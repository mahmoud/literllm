"""Pricing edge cases. Every expected value was computed by litellm 1.113.3."""

from __future__ import annotations

import math

import pytest

import literllm
from literllm.cost import ModelNotMappedError, response_cost


def close(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert math.isclose(g, w, rel_tol=1e-9, abs_tol=1e-15), (got, want)


@pytest.mark.parametrize(
    "prompt_tokens,want",
    [
        # the band starts above its floor: exactly 200k stays in the base tier
        (200_000, (0.25, 0.01)),
        (200_001, (0.5000025, 0.015)),
    ],
)
def test_tier_above_200k_is_decided_by_prompt_tokens(prompt_tokens, want):
    close(
        literllm.cost_per_token(model="gemini/gemini-2.5-pro", prompt_tokens=prompt_tokens, completion_tokens=1000),
        want,
    )


def test_openai_cached_tokens_bill_at_the_cache_read_rate():
    usage = literllm.Usage(
        prompt_tokens=2000, completion_tokens=300, total_tokens=2300, prompt_tokens_details={"cached_tokens": 1200}
    )
    close(
        literllm.cost_per_token(model="gpt-4o-mini", custom_llm_provider="openai", usage_object=usage),
        (0.00021, 0.00018),
    )


def test_anthropic_cache_read_and_write_come_out_of_prompt_tokens():
    usage = literllm.Usage(
        prompt_tokens=2000,
        completion_tokens=300,
        total_tokens=2300,
        cache_read_input_tokens=1200,
        cache_creation_input_tokens=400,
    )
    close(
        literllm.cost_per_token(model="claude-haiku-4-5", custom_llm_provider="anthropic", usage_object=usage),
        (0.00102, 0.0015),
    )


def test_anthropic_one_hour_cache_writes_bill_at_the_1h_rate():
    usage = literllm.Usage(
        prompt_tokens=2000,
        completion_tokens=300,
        total_tokens=2300,
        prompt_tokens_details={
            "cache_write_tokens": 400,
            "cache_creation_token_details": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 300},
        },
    )
    close(
        literllm.cost_per_token(model="claude-sonnet-4-6", custom_llm_provider="anthropic", usage_object=usage),
        (0.006975, 0.0045),
    )


def test_gemini_audio_input_and_reasoning_output():
    usage = literllm.Usage(
        prompt_tokens=1500,
        completion_tokens=900,
        total_tokens=2400,
        prompt_tokens_details={"audio_tokens": 1000, "text_tokens": 500},
        completion_tokens_details={"reasoning_tokens": 600, "text_tokens": 300},
    )
    close(
        literllm.cost_per_token(model="gemini/gemini-2.5-flash", custom_llm_provider="gemini", usage_object=usage),
        (0.00115, 0.00225),
    )


@pytest.mark.parametrize("tier,want", [("priority", (0.00045, 0.0018)), ("flex", (0.000125, 0.0005))])
def test_service_tier_reads_the_tier_price(tier, want):
    close(
        literllm.cost_per_token(model="gpt-5-mini", prompt_tokens=1000, completion_tokens=500, service_tier=tier), want
    )


def test_image_output_tokens_bill_at_the_image_token_rate():
    usage = literllm.Usage(
        prompt_tokens=100, completion_tokens=1000, total_tokens=1100, completion_tokens_details={"image_tokens": 1000}
    )
    close(
        literllm.cost_per_token(model="gpt-image-1", custom_llm_provider="openai", usage_object=usage),
        (0.0005, 0.04),
    )


@pytest.mark.parametrize("model,want", [("deepgram/nova-2", 0.0064503), ("whisper-1", 0.009)])
def test_per_second_transcription(model, want):
    close(literllm.cost_per_token(model=model, audio_transcription_file_duration=90.0), (want, 0.0))


def test_unmapped_model_raises_model_not_mapped():
    with pytest.raises(ModelNotMappedError) as info:
        literllm.cost_per_token(model="openai/literllm-unmapped", prompt_tokens=10)
    assert str(info.value) == (
        "This model isn't mapped yet. model=openai/literllm-unmapped, custom_llm_provider=openai. "
        "Add it here - https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json."
    )


def test_unmapped_model_has_no_response_cost():
    response = literllm.ModelResponse(model="literllm-unmapped", usage={"prompt_tokens": 1, "completion_tokens": 1})
    assert response_cost(response, provider="openai", model="literllm-unmapped") is None


def _chat(model, provider, usage, annotations=None):
    message = {"role": "assistant", "content": "hi"}
    if annotations:
        message["annotations"] = annotations
    response = literllm.ModelResponse(
        model=model, choices=[{"index": 0, "finish_reason": "stop", "message": message}], usage=usage
    )
    response._hidden_params["custom_llm_provider"] = provider
    return response


USAGE = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}


@pytest.mark.parametrize(
    "model,provider,want",
    [
        ("gpt-4o-mini", "openai", 0.07545),
        ("claude-sonnet-4-6", "anthropic", 0.0405),
        # Gemini 2.x bills one grounded prompt however many queries ran
        ("gemini/gemini-2.5-flash", "gemini", 0.03655),
    ],
)
def test_completion_cost_adds_web_search(model, provider, want):
    response = _chat(model, provider, {**USAGE, "server_tool_use": {"web_search_requests": 3}})
    assert math.isclose(literllm.completion_cost(response), want, rel_tol=1e-9)


def test_completion_cost_reads_the_served_tier():
    response = _chat("gpt-5-mini", "openai", USAGE)
    response.service_tier = "priority"
    assert math.isclose(literllm.completion_cost(response), 0.00225, rel_tol=1e-9)


def test_openai_url_citation_bills_one_search():
    response = _chat("gpt-4o-mini", "openai", USAGE, annotations=[{"type": "url_citation", "url_citation": {"url": "x"}}])
    assert math.isclose(literllm.completion_cost(response), 0.02545, rel_tol=1e-9)


def _transcription(usage=None, duration=None):
    response = literllm.TranscriptionResponse(text="hi", usage=usage)
    if duration is not None:
        response.duration = duration
    return response


@pytest.mark.parametrize(
    "model,provider,response,want",
    [
        ("nova-2", "deepgram", _transcription(usage={"type": "duration", "seconds": 30}), 0.0021501),
        ("whisper-1", "openai", _transcription(duration=90.0), 0.009),
        (
            "gpt-4o-transcribe",
            "openai",
            _transcription(
                usage={
                    "type": "tokens",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                    "input_token_details": {"audio_tokens": 80, "text_tokens": 20},
                }
            ),
            0.00103,
        ),
    ],
)
def test_transcription_cost(model, provider, response, want):
    assert math.isclose(
        response_cost(response, provider=provider, model=model, call_type="transcription"), want, rel_tol=1e-9
    )


def test_gemini_image_without_usage_bills_per_image():
    response = literllm.ImageResponse(data=[{"b64_json": "x"}, {"b64_json": "y"}])
    assert math.isclose(
        response_cost(response, provider="gemini", model="gemini-3-pro-image", call_type="image_generation"),
        0.268,
        rel_tol=1e-9,
    )


def test_gpt_image_bills_its_token_usage():
    response = literllm.ImageResponse(
        data=[{"b64_json": "x"}],
        usage={
            "input_tokens": 50,
            "output_tokens": 4160,
            "total_tokens": 4210,
            "input_tokens_details": {"text_tokens": 50, "image_tokens": 0},
        },
    )
    assert math.isclose(
        response_cost(response, provider="openai", model="gpt-image-1", call_type="image_generation"),
        0.16665,
        rel_tol=1e-9,
    )
