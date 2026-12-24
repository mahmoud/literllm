"""litellm's exception names, status codes and fields, without the openai SDK (D3).

Every class derives from ``APIError`` and carries ``status_code``,
``message``, ``llm_provider`` and ``model``. Default status codes are
litellm 1.113.3's (``litellm/exceptions.py``).
"""

from __future__ import annotations


class APIError(Exception):
    default_status_code: int | None = 500
    fixed_fields: dict = {}
    response = None

    def __init__(self, message="", llm_provider=None, model=None, status_code=None, response=None, **extra):
        self.status_code = status_code if status_code is not None else self.default_status_code
        self.message = f"literllm.{type(self).__name__}: {message}"
        self.llm_provider = llm_provider
        self.model = model
        self.response = response
        for k, v in extra.items():
            setattr(self, k, v)
        # litellm's classes stamp these after the provider's fields.
        for k, v in self.fixed_fields.items():
            setattr(self, k, v)
        super().__init__(self.message)

    def __str__(self):
        return self.message

    def __repr__(self):
        return self.message


class APIConnectionError(APIError):
    default_status_code = 500


class Timeout(APIError):
    default_status_code = 408


class BadRequestError(APIError):
    default_status_code = 400


class AuthenticationError(APIError):
    default_status_code = 401


class PermissionDeniedError(APIError):
    default_status_code = 403


class NotFoundError(APIError):
    default_status_code = 404


class UnprocessableEntityError(APIError):
    default_status_code = 422


class RateLimitError(APIError):
    default_status_code = 429
    fixed_fields = {"code": "429", "type": "throttling_error"}


class InternalServerError(APIError):
    default_status_code = 500
    fixed_fields = {"type": "internal_server_error"}


class BadGatewayError(APIError):
    default_status_code = 502


class ServiceUnavailableError(APIError):
    default_status_code = 503


class ContextWindowExceededError(BadRequestError):
    default_status_code = 400


class PaymentRequiredError(BadRequestError):
    """litellm's ``PaymentRequiredError``: a 402, a ``BadRequestError`` subclass."""

    default_status_code = 402


class ContentPolicyViolationError(BadRequestError):
    default_status_code = 400


class UnsupportedParamsError(BadRequestError):
    default_status_code = 400


class ModelNotMappedError(Exception):
    """litellm's ``ModelNotMappedError``: the model has no price-map entry. Like
    litellm's, it is a plain ``Exception``, not an ``APIError``."""


__all__ = [
    "APIConnectionError",
    "APIError",
    "AuthenticationError",
    "BadGatewayError",
    "BadRequestError",
    "ContentPolicyViolationError",
    "ContextWindowExceededError",
    "InternalServerError",
    "ModelNotMappedError",
    "NotFoundError",
    "PaymentRequiredError",
    "PermissionDeniedError",
    "RateLimitError",
    "ServiceUnavailableError",
    "Timeout",
    "UnprocessableEntityError",
    "UnsupportedParamsError",
]
