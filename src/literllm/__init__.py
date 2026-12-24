"""literllm: litellm's API for OpenAI, Anthropic, Gemini and Deepgram, on httpx alone.

Importing literllm loads only its exception and response classes; the HTTP
client, the provider modules and the price map load on first use.
"""

from ._version import __version__
from .exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadGatewayError,
    BadRequestError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    UnprocessableEntityError,
    UnsupportedParamsError,
)
from .types import (
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Function,
    ImageObject,
    ImageResponse,
    Message,
    ModelResponse,
    ModelResponseStream,
    ServerToolUse,
    StreamingChoices,
    TranscriptionResponse,
    Usage,
)

# Entries are CustomLogger instances or "posthog".
callbacks: list = []

_LAZY = {
    "completion": "chat",
    "acompletion": "chat",
    "transcription": "audio",
    "atranscription": "audio",
    "image_generation": "images",
    "aimage_generation": "images",
    "stream_chunk_builder": "_stream",
    "cost_per_token": "cost",
    "completion_cost": "cost",
    "get_max_tokens": "_models",
    "get_supported_openai_params": "_models",
    "supports_function_calling": "_models",
    "supports_reasoning": "_models",
    "supports_response_schema": "_models",
    "CustomLogger": "_callbacks",
}


def __getattr__(name):
    if name == "model_cost":
        from ._models import model_cost

        return model_cost()
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'literllm' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(f"{__name__}.{mod}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | {"model_cost"})


__all__ = [
    "APIConnectionError",
    "APIError",
    "AuthenticationError",
    "BadGatewayError",
    "BadRequestError",
    "ChatCompletionMessageToolCall",
    "Choices",
    "ContentPolicyViolationError",
    "ContextWindowExceededError",
    "CustomLogger",
    "Delta",
    "Function",
    "ImageObject",
    "ImageResponse",
    "InternalServerError",
    "Message",
    "ModelResponse",
    "ModelResponseStream",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
    "ServerToolUse",
    "ServiceUnavailableError",
    "StreamingChoices",
    "Timeout",
    "TranscriptionResponse",
    "UnprocessableEntityError",
    "UnsupportedParamsError",
    "Usage",
    "acompletion",
    "aimage_generation",
    "atranscription",
    "callbacks",
    "completion",
    "completion_cost",
    "cost_per_token",
    "get_max_tokens",
    "get_supported_openai_params",
    "image_generation",
    "model_cost",
    "stream_chunk_builder",
    "supports_function_calling",
    "supports_reasoning",
    "supports_response_schema",
    "transcription",
]
