"""Provider modules and the rules every call shares: model strings, keys, bases.

Each provider module (``openai``, ``anthropic``, ``gemini``, ``deepgram``) is
imported on first use and exposes pure functions the entry points call:

- ``API_KEY_ENV``, ``API_BASE_ENV`` (tuples, first set wins), ``DEFAULT_API_BASE``
- ``supported_params(model, request_type="chat_completion") -> list[str]``
- ``chat_request(model, messages, params, *, api_key, api_base, stream) -> Request``
- ``chat_response(model, payload, *, messages, params) -> ModelResponse``
- ``ChatStream(model, *, messages, params)``: ``feed(line) -> list[ModelResponseStream]``,
  ``finish() -> list[ModelResponseStream]``
- ``error_for(status, text, headers, model) -> APIError | None``
- where the provider has them: ``stt_request``/``stt_response`` and
  ``image_request``/``image_response``

``params`` holds only the keywords the caller passed (never ``None``),
``extra_headers`` included; ``api_key``, ``api_base``, ``timeout`` and
``metadata`` are handled by the entry points.
"""

from __future__ import annotations

import importlib
import os

from .. import exceptions
from .._models import split_model


def module(provider: str):
    return importlib.import_module(f"{__name__}.{provider}")


def resolve(model: str):
    """``(provider, name, module)`` for a model string."""
    provider, name = split_model(model)
    return provider, name, module(provider)


def credentials(mod, provider: str, model: str, api_key=None, api_base=None) -> tuple[str, str]:
    """The key and base for a call: the arguments, else the environment, else the default.

    No key at all raises ``AuthenticationError`` before any request.
    """
    key = api_key
    if not key:
        for var in mod.API_KEY_ENV:
            key = os.environ.get(var)
            if key:
                break
    token_env = getattr(mod, "AUTH_TOKEN_ENV", ())
    if not key:
        # A provider that also takes a bearer token (Anthropic's ANTHROPIC_AUTH_TOKEN).
        token = next((os.environ[v] for v in token_env if os.environ.get(v, "").strip()), None)
        if token:
            key = mod.AuthToken(token)
    if not key:
        also = f" (nor {', '.join(token_env)})" if token_env else ""
        raise exceptions.AuthenticationError(
            message=f"{mod.API_KEY_ENV[0]} is not set and no api_key was passed{also}",
            llm_provider=provider,
            model=model,
        )
    base = api_base
    if not base:
        for var in mod.API_BASE_ENV:
            base = os.environ.get(var)
            if base:
                break
    return key, (base or mod.DEFAULT_API_BASE)
