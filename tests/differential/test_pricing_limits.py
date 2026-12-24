"""Pricing P1 to P5 and limits L1 to L2: no HTTP."""

from __future__ import annotations

import math

import litellm
import pytest

import literllm

CHAT_MODELS = [
    "gpt-4o-mini",
    "gpt-5-mini",
    "claude-haiku-4-5",
    "claude-sonnet-4-6",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-pro",
    "gemini/gemini-3.8-flash",
]
PROVIDER_OF = {
    "gpt-4o-mini": "openai",
    "gpt-5-mini": "openai",
    "claude-haiku-4-5": "anthropic",
    "claude-sonnet-4-6": "anthropic",
    "gemini/gemini-2.5-flash": "gemini",
    "gemini/gemini-2.5-pro": "gemini",
    "gemini/gemini-3.8-flash": "gemini",
}
ALL_MODELS = CHAT_MODELS + [
    "whisper-1",
    "gpt-4o-transcribe",
    "gpt-image-1",
    "gemini/gemini-3-pro-image",
    "gemini/gemini-2.5-flash-image",
    "deepgram/nova-2",
]


def _close(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert math.isclose(x, y, rel_tol=0, abs_tol=1e-12), (a, b)


def _both(fn):
    out = []
    for lib in (litellm, literllm):
        try:
            out.append(fn(lib))
        except Exception as e:  # noqa: BLE001
            out.append(e)
    return out


@pytest.mark.parametrize("model", CHAT_MODELS)
def test_p1_cost_per_token(model):
    a, b = _both(lambda lib: lib.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=500))
    _close(a, b)


def test_p2_tiered_above_200k():
    a, b = _both(
        lambda lib: lib.cost_per_token(model="gemini/gemini-2.5-pro", prompt_tokens=250_000, completion_tokens=1000)
    )
    _close(a, b)


USAGE_CACHED = {
    "openai": {
        "prompt_tokens": 2000,
        "completion_tokens": 300,
        "total_tokens": 2300,
        "prompt_tokens_details": {"cached_tokens": 1200},
    },
    "anthropic": {
        "prompt_tokens": 2000,
        "completion_tokens": 300,
        "total_tokens": 2300,
        "cache_read_input_tokens": 1200,
        "cache_creation_input_tokens": 400,
    },
    "gemini": {
        "prompt_tokens": 2000,
        "completion_tokens": 300,
        "total_tokens": 2300,
        "prompt_tokens_details": {"cached_tokens": 1200},
    },
}
CACHED_MODEL = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-4-5", "gemini": "gemini/gemini-2.5-flash"}


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_p3_cached_usage(provider):
    usage = USAGE_CACHED[provider]
    a, b = _both(
        lambda lib: lib.cost_per_token(
            model=CACHED_MODEL[provider],
            custom_llm_provider=provider,
            usage_object=lib.Usage(**usage),
        )
    )
    _close(a, b)


AUDIO_REASONING = {
    "gemini": (
        "gemini/gemini-2.5-flash",
        {
            "prompt_tokens": 1500,
            "completion_tokens": 900,
            "total_tokens": 2400,
            "prompt_tokens_details": {"audio_tokens": 1000, "text_tokens": 500},
            "completion_tokens_details": {"reasoning_tokens": 600, "text_tokens": 300},
        },
    ),
    "openai": (
        "gpt-5-mini",
        {
            "prompt_tokens": 1500,
            "completion_tokens": 900,
            "total_tokens": 2400,
            "completion_tokens_details": {"reasoning_tokens": 600},
        },
    ),
}


@pytest.mark.parametrize("provider", list(AUDIO_REASONING))
def test_p4_audio_and_reasoning(provider):
    model, usage = AUDIO_REASONING[provider]
    a, b = _both(
        lambda lib: lib.cost_per_token(model=model, custom_llm_provider=provider, usage_object=lib.Usage(**usage))
    )
    _close(a, b)


@pytest.mark.parametrize("model", ["deepgram/nova-2", "whisper-1"])
def test_p5_per_second(model):
    a, b = _both(lambda lib: lib.cost_per_token(model=model, audio_transcription_file_duration=90.0))
    _close(a, b)


@pytest.mark.parametrize("model", ALL_MODELS + ["literllm-unmapped-model"])
def test_l1_get_max_tokens(model):
    a, b = _both(lambda lib: lib.get_max_tokens(model))
    if isinstance(a, BaseException):
        assert type(b) is type(a) and str(b) == str(a), (a, b)
    else:
        assert a == b


@pytest.mark.parametrize("model", CHAT_MODELS)
def test_l2_supported_params_chat(model):
    provider = PROVIDER_OF[model]
    a, b = _both(lambda lib: lib.get_supported_openai_params(model=model, custom_llm_provider=provider))
    assert set(b) <= set(a), set(b) - set(a)
    assert ("temperature" in a) == ("temperature" in b)


@pytest.mark.parametrize("model,provider", [("deepgram/nova-2", "deepgram"), ("whisper-1", "openai")])
def test_l2_supported_params_transcription(model, provider):
    a, b = _both(
        lambda lib: lib.get_supported_openai_params(
            model=model, custom_llm_provider=provider, request_type="transcription"
        )
    )
    if isinstance(a, BaseException):
        # litellm 1.113.3 raises for whisper-1 here; literllm raises the same class.
        assert type(b) is type(a), (a, b)
    else:
        assert a == b


# The chat models plus the ones the first application runs dspy programs on, with
# and without a provider prefix, and names no provider maps.
SUPPORTS_MODELS = CHAT_MODELS + [
    "gemini/gemini-3.1-pro-preview",
    "anthropic/claude-sonnet-4-6",
    "anthropic/claude-opus-4-8",
    "claude-opus-4-6",
    "openai/gpt-4o-mini",
    "gpt-5",
    "o3-mini",
    "whisper-1",
    "deepgram/nova-2",
    "gemini/literllm-unmapped-model",
    "literllm-unmapped-model",
]


@pytest.mark.parametrize("key", ["supports_function_calling", "supports_response_schema", "supports_reasoning"])
@pytest.mark.parametrize("model", SUPPORTS_MODELS)
def test_l3_supports(model, key):
    a, b = _both(lambda lib: getattr(lib, key)(model))
    assert a == b, (a, b)


@pytest.mark.parametrize("key", ["supports_function_calling", "supports_response_schema", "supports_reasoning"])
@pytest.mark.parametrize("model", CHAT_MODELS)
def test_l3_supports_with_provider(model, key):
    provider = PROVIDER_OF[model]
    a, b = _both(lambda lib: getattr(lib, key)(model, custom_llm_provider=provider))
    assert a == b, (a, b)


@pytest.mark.parametrize("key", ["supports_function_calling", "supports_response_schema", "supports_reasoning"])
def test_l3_supports_other_provider(key):
    # DIVERGENCES.md D1: a provider literllm does not build supports nothing,
    # whatever litellm's map says for it.
    model = "mistral/mistral-large-latest"
    a, b = _both(lambda lib: getattr(lib, key)(model))
    assert a is True
    assert b is False
