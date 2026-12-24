"""Ported from litellm tests/unit/litellm_core_utils/test_exception_mapping_utils.py.

litellm maps an exception object with ``exception_type``; literllm maps the HTTP
status and body it received with the provider's ``error_for`` (then the generic
status mapping), so each port feeds the same status and body to that path.
"""

import asyncio
import importlib
import json

import httpx
import pytest

import literllm
from literllm import _http, exceptions
from literllm.providers import gemini as gemini_provider


def mapped(provider, status, text="upstream failure", model="test-model", headers=None):
    mod = importlib.import_module(f"literllm.providers.{provider}")
    request = httpx.Request("POST", "https://user:pw@provider.example/v1/chat?key=secret")
    resp = httpx.Response(status, content=text.encode(), headers=headers or {}, request=request)
    return _http._status_error(resp, provider, model, mod.error_for)


@pytest.mark.parametrize("code", ["cyber_policy", "invalid_prompt"])
def test_openai_cyber_policy_uses_the_structured_error_code(code):
    body = {"code": code, "message": "Request mentions cyber_policy", "type": "invalid_request_error"}
    exc = mapped("openai", 400, json.dumps({"error": body}), model="gpt-6-astra")
    assert isinstance(exc, literllm.BadRequestError)
    assert isinstance(exc, literllm.ContentPolicyViolationError) == (code == "cyber_policy")
    if code == "cyber_policy":
        assert exc.code == code
        assert exc.body == body
        assert exc.status_code == 400


context_window_test_cases = [
    (
        '"{\n  "error": {\n    "message": "Your input exceeds the context window of this model. '
        'Please adjust your input and try again.",\n    "type": "invalid_request_error",\n'
        '    "param": "input",\n    "code": "context_length_exceeded"\n  }\n}"',
        True,
    ),
    ("An error occurred: The input exceeds the model's maximum context limit of 8192 tokens.", True),
    ("Some text before, this model's maximum context length is 4096 tokens. Some text after.", True),
    ("Validation Error: string too long. expected a string with maximum length 1000.", True),
    ("Your prompt is longer than the model's context length of 2048.", True),
    ("AWS Bedrock Error: The request payload size has exceed context limit.", True),
    (
        "Input tokens exceed the configured limit of 272000 tokens. Your messages resulted in 509178 tokens. Please reduce the length of the messages.",
        True,
    ),
    ("`inputs` tokens + `max_new_tokens` must be <= 4096", True),
    ("request (67311 tokens) exceeds the available context size (65536 tokens), try increasing it", True),
    ("The input token count exceeds the maximum number of tokens allowed 1048576.", True),
    (
        'GeminiException BadRequestError - {\n  "error": {\n    "code": 400,\n    "message": "The input token count exceeds the maximum number of tokens allowed 1048576.",\n    "status": "INVALID_ARGUMENT"\n  }\n}\n',
        True,
    ),
    ("The input token count (2800010) exceeds the maximum number of tokens allowed (1048575).", True),
    (
        'GeminiException BadRequestError - {\n  "error": {\n    "code": 400,\n    "message": "The input token count (2800010) exceeds the maximum number of tokens allowed (1048575).",\n    "status": "INVALID_ARGUMENT"\n  }\n}\n',
        True,
    ),
    ("ERROR: THIS MODEL'S MAXIMUM CONTEXT LENGTH IS 1024.", True),
    ("Current length is 132784 while limit is 131000", True),
    (
        "CerebrasException - Please reduce the length of the messages or completion. Current length is 50000 while limit is 40000",
        True,
    ),
    ("Invalid 'input[0]': maximum input length is 8192 tokens.", True),
    (
        "OpenAIException - Error code: 400 - {'error': {'message': \"Invalid 'input[0]': maximum input length is 8192 tokens.\", 'type': 'invalid_request_error'}}",
        True,
    ),
    ("Invalid 'metadata': maximum input length is 512 characters.", False),
    (
        '{"error":{"message":"Input too long: 150055 input tokens, limit is 131072 for this model","code":"upstream_rejected"}}',
        True,
    ),
    ("Input should be 'error' or 'truncate', field: 'context_length_exceeded_behavior', value: 'foo'", False),
    ("A generic API error occurred.", False),
    ("Invalid API Key provided.", False),
    ("Rate limit reached for requests.", False),
    ("The context is large, but acceptable.", False),
    ("", False),
    (
        "Invalid 'user': string too long. Expected a string with maximum length 64, but got a string with length 123 instead.",
        False,
    ),
    ('{"error": {"message": "Invalid \'user\': string too long.", "code": "string_above_max_length"}}', False),
]


@pytest.mark.parametrize("error_str, expected", context_window_test_cases)
def test_is_error_str_context_window_exceeded(error_str, expected):
    exc = mapped("openai", 400, error_str)
    assert isinstance(exc, literllm.ContextWindowExceededError) == expected


class TestExceptionCheckers:
    def test_is_error_str_rate_limit_ignores_embedded_numbers(self):
        error_str = "Invalid user message={'role': 'user', 'content': [{'text': 'payload429snippet'}]}"
        assert not isinstance(mapped("openai", 400, error_str), literllm.RateLimitError)

    def test_is_error_str_rate_limit_detects_true_rate_limit(self):
        error_str = "RateLimitError: OpenAIException - You exceeded your current quota. (status code 429)"
        assert isinstance(mapped("openai", 429, error_str), literllm.RateLimitError)

    def test_bare_429_in_body_is_ignored_when_status_code_says_otherwise(self):
        error_str = (
            '{"error":{"message":"`tools` must not be an empty array",'
            '"type":"invalid_request_error"},'
            '"prompt_token_ids":[9906,429,1234]}'
        )
        assert not isinstance(mapped("openai", 400, error_str), literllm.RateLimitError)

    def test_rate_limit_phrase_is_honoured_under_a_non_429_status(self):
        assert isinstance(mapped("openai", 400, "rate limit exceeded"), literllm.RateLimitError)


@pytest.mark.parametrize(
    "error_message, should_raise_context_window",
    [
        ("The input token count (2800010) exceeds the maximum number of tokens allowed (1048575).", True),
        ("The input token count exceeds the maximum number of tokens allowed (1048576).", True),
        ("A generic error occurred.", False),
    ],
)
def test_gemini_context_window_error_mapping(error_message, should_raise_context_window):
    exc = mapped("gemini", 400, error_message, model="gemini-2.0-flash")
    assert isinstance(exc, literllm.ContextWindowExceededError) == should_raise_context_window


@pytest.mark.parametrize(
    "error_message",
    [
        "prompt is too long: 250000 tokens > 200000 maximum",
        "AnthropicException - input length and max_tokens exceed context limit: "
        "200000 + 8000 > 200000, decrease input length or max_tokens and try again",
    ],
)
def test_anthropic_context_window_error_mapping(error_message):
    exc = mapped("anthropic", 400, error_message, model="claude-sonnet-4-5")
    assert isinstance(exc, literllm.ContextWindowExceededError)
    assert exc.status_code == 400
    assert exc.llm_provider == "anthropic"


class TestGetBodyErrorCode:
    def test_parses_int_code(self):
        body = '{"error":{"message":"high demand","type":"upstream_error","param":"","code":429}}'
        assert gemini_provider._body_code(body) == 429

    def test_parses_string_code(self):
        assert gemini_provider._body_code('{"error":{"message":"x","code":"503"}}') == 503

    def test_returns_none_on_non_json(self):
        assert gemini_provider._body_code("not json") is None

    def test_returns_none_when_no_error_key(self):
        assert gemini_provider._body_code('{"ok":true}') is None

    def test_returns_none_when_no_code_key(self):
        assert gemini_provider._body_code('{"error":{"message":"x"}}') is None


@pytest.mark.parametrize(
    "status_code, error_body, expected_exception",
    [
        (
            500,
            '{"error":{"message":" This model is currently experiencing high demand.'
            " Spikes in demand are usually temporary. Please try again later."
            ' (request id: x)","type":"upstream_error","param":"","code":429}}',
            literllm.RateLimitError,
        ),
        (503, '{"error":{"message":"upstream unavailable","type":"upstream_error","param":"","code":429}}', literllm.RateLimitError),
        (502, '{"error":{"message":"bad gateway","code":429}}', literllm.RateLimitError),
        (500, '{"error":{"message":"server boom","code":500}}', literllm.InternalServerError),
        (500, "plain text 500 error", literllm.InternalServerError),
        (400, '{"error":{"message":"malformed","code":429}}', literllm.BadRequestError),
        (401, '{"error":{"message":"bad key","code":429}}', literllm.AuthenticationError),
    ],
)
def test_gemini_upstream_error_body_code_429_maps_to_rate_limit(status_code, error_body, expected_exception):
    assert isinstance(mapped("gemini", status_code, error_body, model="gemini-2.5-flash"), expected_exception)


@pytest.mark.parametrize(
    "status_code, message, expected_exception",
    [
        (400, "Invalid 'temperature'", literllm.BadRequestError),
        (401, "Invalid API key", literllm.AuthenticationError),
        (403, "Project does not have access to this endpoint", literllm.PermissionDeniedError),
        (404, "The model does not exist", literllm.NotFoundError),
    ],
)
def test_openai_invalid_request_error_respects_status_code(status_code, message, expected_exception):
    exc = mapped("openai", status_code, json.dumps({"error": {"message": message, "type": "invalid_request_error"}}))
    assert type(exc) is expected_exception
    assert exc.status_code == status_code
    assert message in exc.message


# The 429 row is left out: over the wire litellm's openai path reads the SDK's
# "Error code: 429 - ..." string and maps a rate limit, as literllm does (C12).
@pytest.mark.parametrize("status_code", [409, 422, 500, 503])
def test_openai_invalid_request_error_keeps_bad_request_for_statuses_other_than_401_403_and_404(status_code):
    message = "Cannot cancel a batch that is already completed."
    exc = mapped("openai", status_code, json.dumps({"error": {"message": message, "type": "invalid_request_error"}}))
    assert type(exc) is literllm.BadRequestError
    assert message in exc.message


@pytest.mark.parametrize(
    "status_code, expected_exception, param, code",
    [
        (401, literllm.AuthenticationError, "organization", "mismatched_organization"),
        (403, literllm.PermissionDeniedError, "model", "model_access_denied"),
        (404, literllm.NotFoundError, "id", None),
    ],
)
def test_openai_invalid_request_error_401_403_and_404_keep_the_provider_error_fields(
    status_code, expected_exception, param, code
):
    provider_error = {
        "message": "The request was rejected.",
        "type": "invalid_request_error",
        "param": param,
        "code": code,
    }
    exc = mapped("openai", status_code, json.dumps({"error": provider_error}), model="gpt-5-mini")
    assert type(exc) is expected_exception
    assert (exc.status_code, exc.type, exc.param, exc.code) == (status_code, "invalid_request_error", param, code)
    assert exc.body == provider_error
    assert exc.message.count(expected_exception.__name__) == 1


@pytest.mark.parametrize(
    "error_detail, expected_exception",
    [("model_not_found", literllm.NotFoundError), ("content_policy_violation", literllm.ContentPolicyViolationError)],
)
def test_openai_invalid_request_error_403_keeps_specialized_mappings(error_detail, expected_exception):
    body = {"error": {"message": "Rejected.", "type": "invalid_request_error", "code": error_detail}}
    assert type(mapped("openai", 403, json.dumps(body))) is expected_exception


def test_an_openai_style_403_maps_to_permission_denied():
    exc = mapped("openai", 403, "Invalid API key")
    # D3: literllm's message prefix names literllm where litellm's names litellm.
    assert (type(exc), exc.status_code, exc.message, exc.llm_provider, exc.model) == (
        literllm.PermissionDeniedError,
        403,
        "literllm.PermissionDeniedError: OpenAIException - Invalid API key",
        "openai",
        "test-model",
    )


UPSTREAM_STATUS_CODES = (400, 401, 402, 403, 404, 408, 422, 429, 500, 503)
OPENAI_SHAPED = {
    400: (literllm.BadRequestError, 400),
    401: (literllm.AuthenticationError, 401),
    402: (exceptions.PaymentRequiredError, 402),
    403: (literllm.PermissionDeniedError, 403),
    404: (literllm.NotFoundError, 404),
    408: (literllm.Timeout, 408),
    422: (literllm.BadRequestError, 422),
    429: (literllm.RateLimitError, 429),
    500: (literllm.InternalServerError, 500),
    503: (literllm.ServiceUnavailableError, 503),
}
DEVIATIONS_FROM_THE_OPENAI_SHAPE = {"openai": {402: (literllm.APIError, 402)}}
PROVIDERS_WITH_A_HANDLER = ("anthropic", "gemini", "openai")


@pytest.mark.parametrize("status_code", UPSTREAM_STATUS_CODES)
@pytest.mark.parametrize("provider", PROVIDERS_WITH_A_HANDLER)
def test_an_upstream_status_maps_to_one_exception_per_provider(provider, status_code):
    expected_class, expected_status = DEVIATIONS_FROM_THE_OPENAI_SHAPE.get(provider, {}).get(
        status_code, OPENAI_SHAPED[status_code]
    )
    exc = mapped(provider, status_code)
    assert type(exc) is expected_class
    assert exc.status_code == expected_status


@pytest.mark.parametrize("status_code", UPSTREAM_STATUS_CODES)
@pytest.mark.parametrize("provider", PROVIDERS_WITH_A_HANDLER)
def test_a_mapped_exception_keeps_the_provider_and_model_it_came_from(provider, status_code):
    exc = mapped(provider, status_code)
    assert exc.llm_provider == provider
    assert exc.model == "test-model"


@pytest.mark.parametrize(
    "message",
    ['{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}', "upstream failure"],
)
def test_an_anthropic_529_stays_an_internal_server_error_that_carries_the_529(message):
    exc = mapped("anthropic", 529, message, model="claude-opus-5-5")
    assert (type(exc), exc.status_code, exc.provider_status_code) == (literllm.InternalServerError, 500, 529)


@pytest.mark.parametrize("status_code", [400, 404])
def test_an_anthropic_client_error_naming_overloaded_carries_no_overload_status(status_code):
    exc = mapped("anthropic", status_code, "model: claude-Overloaded", model="claude-opus-5-5")
    assert isinstance(exc, literllm.InternalServerError)
    assert exc.provider_status_code is None


def test_an_anthropic_500_carries_its_own_status_as_the_provider_status():
    exc = mapped("anthropic", 500, model="claude-opus-5-5")
    assert isinstance(exc, literllm.InternalServerError)
    assert (exc.status_code, exc.provider_status_code) == (500, 500)


CONTEXT_WINDOW_MESSAGE = "This model's maximum context length is 4096 tokens."
CONTENT_POLICY_MESSAGE = '{"error": {"type": "invalid_request_error", "code": "content_policy_violation"}}'
TIMEOUT_MESSAGE = "Request timed out."


@pytest.mark.parametrize("provider", PROVIDERS_WITH_A_HANDLER)
def test_a_full_context_window_reaches_the_caller_as_the_router_needs_it(provider):
    exc = mapped(provider, 400, CONTEXT_WINDOW_MESSAGE)
    assert type(exc) is literllm.ContextWindowExceededError
    assert exc.status_code == 400


@pytest.mark.parametrize("provider", PROVIDERS_WITH_A_HANDLER)
def test_a_content_policy_block_reaches_the_caller_as_the_router_needs_it(provider):
    expected = literllm.ContentPolicyViolationError if provider == "openai" else literllm.BadRequestError
    exc = mapped(provider, 400, CONTENT_POLICY_MESSAGE)
    assert type(exc) is expected
    assert exc.status_code == 400


@pytest.mark.parametrize("provider", PROVIDERS_WITH_A_HANDLER)
def test_a_timed_out_request_is_a_timeout_for_every_provider(provider):
    exc = mapped(provider, 408, TIMEOUT_MESSAGE)
    assert isinstance(exc, literllm.Timeout)
    assert exc.status_code == 408


def test_anthropic_openai_exception():
    # D10: literllm refuses before any request, with its own message.
    with pytest.raises(literllm.AuthenticationError) as exc_info:
        literllm.completion(model="anthropic/claude-3-sonnet-20240229", messages=[{"role": "user", "content": "hello"}])
    assert "ANTHROPIC_API_KEY" in exc_info.value.message


def test_content_policy_exception_openai(wire):
    wire.reply(
        status=400,
        json={
            "error": {
                "message": "Your request was rejected as a result of our safety system.",
                "type": "invalid_request_error",
                "param": None,
                "code": "content_policy_violation",
            }
        },
    )

    async def stream_response():
        response = await literllm.acompletion(
            model="gpt-3.5-turbo",
            stream=True,
            messages=[{"role": "user", "content": "Gimme the lyrics to Don't Stop Me Now"}],
            api_key="sk-test",
            api_base=wire.url + "/v1",
        )
        async for _chunk in response:
            pass

    with pytest.raises(literllm.ContentPolicyViolationError) as exc_info:
        asyncio.run(stream_response())
    assert exc_info.value.llm_provider == "openai"
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize("provider", ["anthropic"])
def test_exception_mapping(provider):
    error_map = {
        400: literllm.BadRequestError,
        401: literllm.AuthenticationError,
        404: literllm.NotFoundError,
        408: literllm.Timeout,
        429: literllm.RateLimitError,
        500: literllm.InternalServerError,
        503: literllm.ServiceUnavailableError,
    }
    for code, expected_exception in error_map.items():
        assert isinstance(mapped(provider, code, "This is an error message"), expected_exception)


def test_openai_gateway_timeout_error(wire):
    wire.reply(status=504, json={"detail": "Gateway Timeout Error!"})
    with pytest.raises(literllm.Timeout) as exc_info:
        literllm.completion(
            model="openai/gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hello world"}],
            api_key="sk-test",
            api_base=wire.url + "/v1",
        )
    assert exc_info.value.status_code == 504


def test_openai_model_not_supported_keeps_the_upstream_message():
    exc = mapped(
        "openai",
        400,
        '{"error": {"message": "The requested model is not supported.", "code": "model_not_supported"}}',
        model="gpt-5.4",
    )
    assert isinstance(exc, literllm.BadRequestError)
    assert "GitHub Copilot" not in exc.message, exc.message


def test_openai_error_never_mentions_the_copilot_app_permission(monkeypatch):
    monkeypatch.setenv("GITHUB_COPILOT_CLIENT_ID", "Iv23liCustomApp")
    exc = mapped(
        "openai",
        400,
        '{"error": {"message": "The requested model is not supported.", "code": "model_not_supported"}}',
        model="gpt-5.4",
    )
    assert isinstance(exc, literllm.BadRequestError)
    assert "Copilot Requests" not in exc.message, exc.message


@pytest.mark.parametrize("provider", ("openai", "gemini"))
def test_mapped_error_never_carries_a_credential_in_its_param(provider):
    fake_key = "sk-test-fake-0123456789abcdefghijklmn"
    exc = mapped(provider, 400, json.dumps({"error": {"message": "rejected", "param": fake_key}}), model="m")
    assert isinstance(exc, literllm.BadRequestError)
    assert fake_key not in str(getattr(exc, "param", None))


def test_exceptions_base_class():
    with pytest.raises(literllm.RateLimitError) as exc_info:
        raise literllm.RateLimitError(message="BedrockException: Rate Limit Error", model="model", llm_provider="bedrock")
    e = exc_info.value
    assert isinstance(e, literllm.RateLimitError)
    assert e.code == "429"
    assert e.type == "throttling_error"


def _call(sync_mode, model, streaming, api_base):
    kw = dict(
        model=model, messages=[{"role": "user", "content": "Hello world"}], api_key="sk-test", api_base=api_base
    )
    if streaming:
        kw["stream"] = True
    if sync_mode:
        resp = literllm.completion(**kw)
        if streaming:
            for _ in resp:
                pass
        return

    async def run():
        resp = await literllm.acompletion(**kw)
        if streaming:
            async for _ in resp:
                pass

    asyncio.run(run())


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("streaming", [False, True])
def test_exception_with_headers(wire, sync_mode, streaming):
    wire.reply(
        status=429,
        headers={"content-type": "application/json", "retry-after": "30"},
        body=b'{"error":{"message":"Too many requests","type":"rate_limit_error"}}',
    )
    with pytest.raises(literllm.RateLimitError) as exc_info:
        _call(sync_mode, "openai/gpt-3.5-turbo", streaming, wire.url + "/v1")
    assert exc_info.value.litellm_response_headers is not None
    assert exc_info.value.litellm_response_headers["retry-after"] == "30"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("streaming", [True, False])
def test_exception_with_headers_httpx(wire, sync_mode, streaming):
    wire.reply(
        status=429,
        headers={"server": "uvicorn", "retry-after": "30", "content-type": "application/json"},
        body=b"Error code: 429 - Rate Limit Error!",
    )
    with pytest.raises(literllm.RateLimitError) as exc_info:
        _call(sync_mode, "anthropic/claude-haiku-4-5-20251001", streaming, wire.url)
    assert exc_info.value.litellm_response_headers is not None
    assert int(exc_info.value.litellm_response_headers["retry-after"]) == 30


@pytest.mark.parametrize(
    "transport_timeout,reason",
    [
        (httpx.ReadTimeout(""), "ReadTimeout"),
        (httpx.ReadTimeout("Timeout on reading data from socket"), "Timeout on reading data from socket"),
        (httpx.TimeoutException(""), "TimeoutException"),
    ],
    ids=["httpx_read_timeout", "aiohttp_read_timeout", "timeout_base_class"],
)
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_transport_timeout_maps_to_timeout(transport_timeout, reason, provider):
    exc = _http._transport_error(transport_timeout, provider, "glm")
    assert isinstance(exc, literllm.Timeout)
    assert exc.status_code == 408
    assert f"Request timed out. Error_str: {reason}" in str(exc)


@pytest.mark.parametrize("provider", ("gemini",))
def test_gemini_server_error_response_carries_the_upstream_error_body(provider):
    body = '{"error":{"code":500,"message":"Internal error encountered.","status":"INTERNAL"}}'
    exc = mapped(provider, 500, body, model="gemini-3.1-pro")
    assert isinstance(exc, literllm.InternalServerError)
    assert exc.response.status_code == 500
    assert exc.response.json() == json.loads(body)


@pytest.mark.parametrize(
    ("status_code", "message", "mapped_error"),
    (
        (500, "The server had an error processing your request. Sorry about that!", literllm.InternalServerError),
        (520, "Web server is returning an unknown error", literllm.InternalServerError),
        (504, "A timeout occurred", literllm.Timeout),
        (500, "Mistral API raised a streaming error", literllm.APIError),
    ),
)
def test_openai_error_matched_by_its_message_keeps_the_upstream_body(status_code, message, mapped_error):
    body = json.dumps({"error": {"message": message, "type": "server_error", "param": None, "code": None}})
    exc = mapped("openai", status_code, body, model="gpt-5.6", headers={"x-request-id": "req-openai"})
    assert isinstance(exc, mapped_error)
    assert exc.response.text == body
    assert exc.response.headers["x-request-id"] == "req-openai"
    assert "pw" not in str(exc.response.request.url) and "secret" not in str(exc.response.request.url)
    assert exc.response.request.content == b""


_PROVIDER_WIRE_BODY = {"error": {"message": "wire says no", "type": "invalid_request_error"}}


@pytest.mark.parametrize(
    ("status_code", "mapped_error"),
    [
        (400, literllm.BadRequestError),
        (401, literllm.AuthenticationError),
        (404, literllm.NotFoundError),
        (429, literllm.RateLimitError),
    ],
)
def test_mapped_anthropic_error_exposes_the_provider_reply(status_code, mapped_error):
    exc = mapped("anthropic", status_code, json.dumps(_PROVIDER_WIRE_BODY), model="claude-sonnet-4-5")
    assert isinstance(exc, mapped_error)
    assert exc.response.status_code == status_code
    assert exc.response.json() == _PROVIDER_WIRE_BODY


def test_mapped_anthropic_529_reports_one_status_beside_the_provider_reply():
    wire_body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    exc = mapped("anthropic", 529, json.dumps(wire_body), model="claude-sonnet-4-5")
    assert isinstance(exc, literllm.InternalServerError)
    assert (exc.status_code, exc.response.status_code) == (500, 500)
    assert exc.provider_status_code == 529
    assert exc.response.json() == wire_body


@pytest.mark.parametrize(
    ("provider", "wire_status", "message", "mapped_error"),
    [
        ("openai", 524, "A timeout occurred", literllm.Timeout),
        ("openai", 503, "The server had an error processing your request.", literllm.InternalServerError),
        ("openai", 504, "Request timed out", literllm.Timeout),
    ],
)
def test_an_error_mapped_to_another_status_reports_that_status_on_the_provider_reply(
    provider, wire_status, message, mapped_error
):
    # litellm matches the message and exposes the JSON reply; literllm matches the
    # body it received, so the message rides inside the reply body.
    body = {"error": {"message": message, "type": "server_error"}}
    exc = mapped(provider, wire_status, json.dumps(body), model="provider-model")
    assert isinstance(exc, mapped_error)
    assert exc.status_code != wire_status
    assert exc.response.status_code == exc.status_code
    assert exc.response.json() == body


@pytest.mark.parametrize(
    ("provider", "provider_status", "mapped_error", "public_status"),
    [
        ("anthropic", 529, literllm.InternalServerError, 500),
        ("anthropic", 429, literllm.RateLimitError, 429),
        ("openai", 529, literllm.APIError, 529),
        ("openai", 429, literllm.RateLimitError, 429),
    ],
)
def test_a_mapped_provider_error_keeps_the_providers_own_status_beside_its_public_one(
    provider, provider_status, mapped_error, public_status
):
    exc = mapped(provider, provider_status, "upstream failure", model="model-under-test")
    assert type(exc) is mapped_error
    assert "upstream failure" in str(exc)
    assert (exc.status_code, exc.provider_status_code) == (public_status, provider_status)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    ("error_message", "expected_type"),
    [
        (
            "Requested token count exceeds the model's maximum context length of 131072 tokens. "
            "You requested a total of 140000 tokens: 130000 tokens from the input messages and "
            "10000 tokens for the completion. Please reduce the number of tokens in the input "
            "messages or the completion to fit within the limit.",
            literllm.ContextWindowExceededError,
        ),
        (
            "requested token count exceeds the model's maximum context length of 8192 tokens. "
            "you requested a total of 9000 tokens",
            literllm.ContextWindowExceededError,
        ),
        ("max_tokens must be a positive integer", literllm.BadRequestError),
    ],
    ids=["sglang-context-overflow", "lowercase-context-overflow", "unrelated-bad-request"],
)
def test_sglang_context_window_error_mapping(wire, sync_mode, streaming, error_message, expected_type):
    wire.reply(
        status=400,
        json={"object": "error", "message": error_message, "type": "BadRequestError", "param": None, "code": 400},
    )
    with pytest.raises(literllm.BadRequestError) as caught:
        _call(sync_mode, "openai/sglang-model", streaming, wire.url + "/v1")
    assert type(caught.value) is expected_type
    assert caught.value.status_code == 400
    assert error_message in str(caught.value)
    assert caught.value.llm_provider == "openai"


def _embedded_error_details(raw_message):
    """litellm's AnthropicExceptionMapping.embedded_error_details: error.details of the body quoted in the message."""
    start = raw_message.find("{")
    if start < 0:
        return None
    body, _ = json.JSONDecoder().raw_decode(raw_message, start)
    return body["error"].get("details") if body.get("type") == "error" else None


@pytest.mark.parametrize("provider", ("openai",))
@pytest.mark.parametrize(
    ("status", "error_type", "error_code", "mapped_error"),
    [
        (404, "not_found_error", "thread_not_found", literllm.NotFoundError),
        (400, "invalid_request_error", "thread_unsupported_request", literllm.BadRequestError),
    ],
)
def test_anthropic_thread_refusals_keep_their_details_on_openai_compatible_legs(
    provider, status, error_type, error_code, mapped_error
):
    message = json.dumps(
        {
            "type": "error",
            "error": {"type": error_type, "message": "Threads are not supported.", "details": {"error_code": error_code}},
        }
    )
    exc = mapped(provider, status, message)
    assert isinstance(exc, mapped_error)
    assert _embedded_error_details(exc.message) == {"error_code": error_code}


# ---- Corrections after the triage audit: tests first recorded not applicable.

_GUARDRAIL_BLOCK_ERROR = {
    "message": "Content blocked: secret_project_codename pattern detected",
    "param": "None",
    "code": "400",
    "provider_specific_fields": {
        "error": "Content blocked: secret_project_codename pattern detected",
        "pattern": "secret_project_codename",
        "guardrail_name": "block-secret-project",
        "guardrail_mode": "pre_call",
    },
}


def _openai_wire_error(error_type, status_code=400, message=_GUARDRAIL_BLOCK_ERROR["message"]):
    """The ``{"error": ...}`` body litellm's ``_openai_handler_error`` fixture carries."""
    return {**_GUARDRAIL_BLOCK_ERROR, "type": error_type, "code": str(status_code), "message": message}


def test_openai_compatible_vendor_400_keeps_body_but_not_headers():
    exc = mapped(
        "openai",
        400,
        json.dumps({"error": _openai_wire_error("vendor_specific_error")}),
        model="gpt-5.4-mini",
        headers={"openai-organization": "org-1"},
    )

    assert isinstance(exc, literllm.BadRequestError)
    assert exc.body["type"] == "vendor_specific_error"
    # Upstream also asserts ``not exc.response.headers``: litellm rebuilds the response object.
    # literllm's exceptions carry the httpx response it received, headers included (D3).


@pytest.mark.parametrize(
    ("status_code", "mapped_class", "reported_type"),
    [(429, literllm.RateLimitError, "throttling_error"), (500, literllm.InternalServerError, "internal_server_error")],
)
def test_openai_429_and_500_keep_body_but_report_litellm_type(status_code, mapped_class, reported_type):
    wire_error = _openai_wire_error("server_error", status_code, "upstream cannot complete this response")
    exc = mapped("openai", status_code, json.dumps({"error": wire_error}), model="gpt-5.4-mini")

    assert isinstance(exc, mapped_class)
    assert exc.body == {
        **_GUARDRAIL_BLOCK_ERROR,
        "type": "server_error",
        "code": str(status_code),
        "message": "upstream cannot complete this response",
    }
    assert exc.type == reported_type
