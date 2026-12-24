import subprocess
import sys

import pytest

import literllm


def test_import_loads_no_provider_code_or_price_map():
    """D5: importing literllm reads no price map and loads no provider, HTTP or PostHog code."""
    probe = (
        "import sys, literllm\n"
        "loaded = [m for m in sys.modules if m.startswith('literllm.')]\n"
        "heavy = {'literllm._http', 'literllm._models', 'literllm.integrations.posthog'}\n"
        "bad = [m for m in loaded if m in heavy or m.startswith('literllm.providers')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_completion_refuses_keywords_outside_the_list():
    """D6: no **kwargs passthrough; an unknown keyword is a TypeError before any request."""
    with pytest.raises(TypeError):
        literllm.completion(model="openai/gpt-4o-mini", messages=[], api_key="k", seed=1)
    with pytest.raises(TypeError):
        literllm.completion(model="openai/gpt-4o-mini", messages=[], api_key="k", drop_params=True)


def test_other_providers_are_refused_before_any_request(wire):
    """D1: only openai, anthropic, gemini and deepgram."""
    with pytest.raises(literllm.BadRequestError):
        literllm.completion(model="mistral/mistral-large", messages=[], api_key="k", api_base=wire.url)
    assert wire.requests == []
