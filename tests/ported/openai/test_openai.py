"""Ported from litellm 1.113.3 tests/unit/llms/openai/test_openai.py.

litellm injects an SDK or httpx transport; the ports point ``api_base`` at the
recording wire server. Rows for other OpenAI-compatible providers
(perplexity, cerebras, nvidia_nim, litellm_proxy) and the ``sdk`` backend rows
are dropped (D1, D2).
"""

import asyncio
import contextlib
import json

import pytest

import literllm
from literllm.providers import openai

OPENAI_BACKED = [
    None,
    "https://api.openai.com/v1",
    "https://api.openai.com:443/v1",
    "https://southcentralus.privatelink.api.openai.com/v1",
    "https://eu.api.openai.com/v1",
    "https://us.api.openai.com/v1",
    "HTTPS://API.OPENAI.COM/v1/",
]
MSG = [{"role": "user", "content": "hi"}]


def _stream_body(api_base, stream_options=None):
    params = {} if stream_options is None else {"stream_options": stream_options}
    req = openai.chat_request(
        "gpt-4o", MSG, params, api_key="k", api_base=api_base or "https://api.openai.com/v1", stream=True
    )
    return {k: v for k, v in req.json.items() if k == "stream_options"}


@pytest.mark.parametrize("api_base", OPENAI_BACKED)
def test_get_stream_options_defaults_include_usage_on_every_openai_backed_host(api_base):
    assert _stream_body(api_base) == {"stream_options": {"include_usage": True}}


@pytest.mark.parametrize(
    "api_base",
    [
        "https://my-gateway.example/v1",
        "https://api.openai.com.evil.example/v1",
        "https://notapi.openai.com/v1",
        "https://gateway.example/v1?upstream=api.openai.com",
        "https://openai.internal.example/api.openai.com/v1",
    ],
)
def test_get_stream_options_leaves_foreign_hosts_without_a_usage_default(api_base):
    assert _stream_body(api_base) == {}


@pytest.mark.parametrize(
    "api_base", ["https://southcentralus.privatelink.api.openai.com/v1", "https://my-gateway.example/v1"]
)
def test_get_stream_options_passes_caller_stream_options_through_on_any_host(api_base):
    caller_options = {"include_usage": False}
    assert _stream_body(api_base, caller_options) == {"stream_options": caller_options}


def _reply(content="ok", model="gpt-5.6", usage=None, **choice):
    return {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop", **choice}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_acompletion_returns_json_reply_over_injected_transport(wire):
    wire.reply(json=_reply("smoke-json-reply", model="sdk-compat"))
    response = asyncio.run(
        literllm.acompletion(
            model="openai/sdk-compat",
            api_key="openai-key",
            api_base=wire.url + "/v1",
            messages=[{"role": "user", "content": "smoke-json-request"}],
            timeout=7,
        )
    )
    (request,) = wire.requests
    assert request.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer openai-key"
    body = request.json()
    assert body["model"] == "sdk-compat"
    assert body["messages"] == [{"role": "user", "content": "smoke-json-request"}]
    assert not body.get("stream")
    assert response.choices[0].message.content == "smoke-json-reply"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.total_tokens == 15


def test_acompletion_returns_prompt_cache_details_over_injected_transport(wire):
    wire.reply(
        json=_reply(
            "cached reply",
            usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16,
                   "prompt_tokens_details": {"cached_tokens": 7}},
        )
    )
    response = asyncio.run(
        literllm.acompletion(
            model="openai/gpt-5.6", api_key="transport-only", api_base=wire.url + "/v1",
            messages=[{"role": "user", "content": "cached prompt"}],
        )
    )
    assert wire.requests[0].json() == {"messages": [{"role": "user", "content": "cached prompt"}], "model": "gpt-5.6"}
    assert response.usage.prompt_tokens_details.cached_tokens == 7


def test_acompletion_never_sends_the_openai_admin_key_for_a_deployment_without_a_key(wire, monkeypatch):
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "sk-admin-only")
    wire.reply(json=_reply())
    with contextlib.suppress(literllm.AuthenticationError, literllm.InternalServerError):
        asyncio.run(
            literllm.acompletion(
                model="openai/gpt-5.4-mini", api_key="", api_base=wire.url + "/v1",
                messages=[{"role": "user", "content": "who signs this request"}],
            )
        )
    assert all(r.headers.get("authorization") is None for r in wire.requests)


def test_completion_defaults_missing_message_role_and_preserves_omitted_fields(wire):
    wire.reply(
        json={
            "id": "chatcmpl-missing-role",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.4",
            "choices": [{"index": 0, "message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    response = literllm.completion(model="openai/gpt-5.4", api_base=wire.url + "/v1", api_key="sk-test", messages=[{"role": "user", "content": "Hi"}])
    assert len(wire.requests) == 1
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].message.content == "hi"
    assert response.choices[0].finish_reason == "stop"
    assert (response.id, response.created, response.model, response.object) == (
        "chatcmpl-missing-role", 1, "gpt-5.4", "chat.completion"
    )
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (1, 1, 2)


@pytest.mark.parametrize(
    ("status", "expected_error"),
    (
        (400, literllm.BadRequestError),
        (429, literllm.RateLimitError),
        (503, literllm.ServiceUnavailableError),
        (None, literllm.Timeout),
    ),
)
def test_acompletion_preserves_public_errors_for_both_http_clients(wire, status, expected_error):
    if status is None:
        wire.reply(json=_reply(), delay_s=1.0)
    else:
        wire.reply(status=status, json={"error": {"message": "upstream failure", "type": "api_error"}})
    with pytest.raises(expected_error, match="timed out" if status is None else "upstream failure"):
        asyncio.run(
            literllm.acompletion(
                model="openai/sdk-compat", api_key="openai-key", api_base=wire.url + "/v1",
                messages=[{"role": "user", "content": "request"}], timeout=0.2 if status is None else None,
            )
        )


def test_timeout_before_any_reply_has_no_upstream_response(wire):
    wire.reply(json=_reply(), delay_s=1.0)
    with pytest.raises(literllm.Timeout) as raised:
        literllm.completion(model="openai/gpt-5.6", messages=MSG, api_base=wire.url + "/v1", api_key="k", timeout=0.2)
    assert getattr(raised.value, "response", None) is None

    async def stream():
        s = await literllm.acompletion(
            model="openai/gpt-5.6", messages=MSG, api_base=wire.url + "/v1", api_key="k", timeout=0.2, stream=True
        )
        async for _ in s:
            pass

    with pytest.raises(literllm.Timeout) as raised:
        asyncio.run(stream())
    assert getattr(raised.value, "response", None) is None


def _chunk(delta, finish, model="sdk-compat", **extra):
    return json.dumps(
        {"id": "chatcmpl-smoke", "object": "chat.completion.chunk", "created": 0, "model": model,
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
    )


def test_acompletion_streams_text_deltas_over_injected_transport(wire):
    usage = json.dumps({"id": "chatcmpl-smoke", "object": "chat.completion.chunk", "created": 0, "model": "sdk-compat",
                        "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
    wire.reply(sse=[_chunk({"role": "assistant", "content": "Hel"}, None), _chunk({"content": "lo"}, "stop"), usage, "[DONE]"])

    async def run():
        stream = await literllm.acompletion(
            model="openai/sdk-compat", api_key="openai-key", api_base=wire.url + "/v1",
            messages=[{"role": "user", "content": "smoke-stream-request"}], stream=True,
        )
        return [part async for part in stream]

    chunks = asyncio.run(run())
    assert len(wire.requests) == 1
    assert wire.requests[0].json()["stream"] is True
    assert "".join(p.choices[0].delta.content or "" for p in chunks if p.choices and p.choices[0].delta) == "Hello"
    last_finish = next(p.choices[0].finish_reason for p in reversed(chunks) if p.choices and p.choices[0].finish_reason)
    assert last_finish == "stop"


def test_acompletion_streams_tool_call_arguments_over_injected_transport(wire):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Look up weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    wire.reply(sse=[
        _chunk({"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                                "function": {"name": "get_weather", "arguments": ""}}]}, None, model="gpt-5.6"),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}, None, model="gpt-5.6"),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}, "tool_calls", model="gpt-5.6"),
        "[DONE]",
    ])
    messages = [{"role": "user", "content": "weather in Paris"}]

    async def run():
        stream = await literllm.acompletion(
            model="openai/gpt-4o", api_key="transport-only", api_base=wire.url + "/v1",
            messages=messages, tools=tools, stream=True,
        )
        return [part async for part in stream]

    chunks = asyncio.run(run())
    body = wire.requests[0].json()
    assert body["stream"] is True
    assert body["tools"][0]["function"]["name"] == "get_weather"
    assert len(wire.requests) == 1
    rebuilt = literllm.stream_chunk_builder(chunks, messages=messages)
    tool_call = rebuilt.choices[0].message.tool_calls[0]
    assert tool_call.id == "call-1"
    assert tool_call.function.name == "get_weather"
    assert json.loads(tool_call.function.arguments) == {"city": "Paris"}
    assert rebuilt.choices[0].finish_reason == "tool_calls"


def test_openai_tool_calling_sends_schema_and_parses_function_call(wire):
    tools = [{"type": "function", "function": {"name": "get_stock_price",
              "description": "Get the current stock price for a given ticker symbol.",
              "parameters": {"type": "object", "properties": {"ticker": {"type": "string",
                             "description": "The stock ticker symbol."}}, "required": ["ticker"]}}}]
    wire.reply(json={
        "id": "chatcmpl-tool-call", "object": "chat.completion", "created": 0, "model": "gpt-4.1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call-tsla", "type": "function", "function": {"name": "get_stock_price", "arguments": '{"ticker":"TSLA"}'}}]},
            "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
    })
    messages = [{"role": "user", "content": [{"type": "text", "text": "What is TSLA stock price at today?"}]}]
    response = literllm.completion(
        model="openai/gpt-4.1", messages=messages, temperature=0.5, max_tokens=1600, tools=tools,
        api_key="sk-openai-test", api_base=wire.url + "/v1",
    )
    assert wire.requests[0].json() == {"model": "gpt-4.1", "messages": messages, "temperature": 0.5,
                                       "max_tokens": 1600, "tools": tools}
    tool_call = response.choices[0].message.tool_calls[0]
    assert (tool_call.id, tool_call.function.name, tool_call.function.arguments) == (
        "call-tsla", "get_stock_price", '{"ticker":"TSLA"}')
    assert response.choices[0].finish_reason == "tool_calls"


def test_openai_chat_completion_streaming_handler_reasoning_content():
    stream = openai.ChatStream("deepseek-reasoner")
    (response,) = stream.feed("data: " + json.dumps({
        "id": "e89b6501-8ac2-464c-9550-7cd3daf94350", "object": "chat.completion.chunk", "created": 1741037890,
        "model": "deepseek-reasoner", "system_fingerprint": "fp_5417b77867_prod0225",
        "choices": [{"index": 0, "delta": {"content": None, "reasoning_content": "."}, "logprobs": None,
                     "finish_reason": None}],
    }))
    assert response.choices[0].delta.reasoning_content == "."


def _service_tier(wire, is_async):
    wire.reply(json=_reply(model="gpt-4o"))
    kw = dict(model="openai/gpt-4o", messages=[{"role": "user", "content": "Hello, how are you?"}],
              service_tier="priority", api_key="fake-api-key", api_base=wire.url + "/v1")
    asyncio.run(literllm.acompletion(**kw)) if is_async else literllm.completion(**kw)
    assert len(wire.requests) == 1
    body = wire.requests[0].json()
    assert "service_tier" in body
    assert body["service_tier"] == "priority"


def test_openai_service_tier_parameter(wire):
    _service_tier(wire, True)


def test_openai_service_tier_parameter_sync(wire):
    _service_tier(wire, False)


@pytest.mark.parametrize(
    ("api_base", "expected_roles"),
    [("https://api.openai.com/v1", ["system", "user", "assistant", "system", "user"])],
)
def test_openai_config_hoists_a_later_developer_message_only_for_a_model_off_openai_that_rejects_it(api_base, expected_roles):
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "developer", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    req = openai.chat_request("system-first-model", messages, {}, api_key="k", api_base=api_base, stream=False)
    assert [m["role"] for m in req.json["messages"]] == expected_roles


_PROVIDER_HEADERS = {"x-request-id": "req_openai", "x-ratelimit-remaining-requests": "41"}


def _assert_provider_headers_recorded(response):
    assert response._hidden_params["headers"]["x-request-id"] == "req_openai"
    assert response._hidden_params["additional_headers"]["llm_provider-x-request-id"] == "req_openai"
    assert response._hidden_params["additional_headers"]["x-ratelimit-remaining-requests"] == "41"


def _image_kwargs(wire):
    wire.reply(json={"created": 1, "data": [{"b64_json": "aGk="}]},
               headers={"content-type": "application/json", **_PROVIDER_HEADERS})
    return dict(model="openai/gpt-image-2", prompt="a cat", timeout=10, api_key="transport-only", api_base=wire.url + "/v1")


def test_image_generation_records_provider_response_headers(wire):
    _assert_provider_headers_recorded(literllm.image_generation(**_image_kwargs(wire)))


def test_aimage_generation_records_provider_response_headers(wire):
    _assert_provider_headers_recorded(asyncio.run(literllm.aimage_generation(**_image_kwargs(wire))))


_UPSTREAM_ERROR_BODY = (
    '{"error":{"message":"upstream rejected the request","type":"invalid_request_error",'
    '"param":"response_format.type","code":"invalid_value"}}'
)


@pytest.mark.parametrize("route", ["completion", "completion_stream", "acompletion", "acompletion_stream", "image_generation"])
def test_mapped_error_carries_the_upstream_error_response(wire, route):
    wire.reply(status=400, body=_UPSTREAM_ERROR_BODY.encode(),
               headers={"x-request-id": "req_upstream_400", "x-upstream-trace": "trace-7", "content-type": "application/json"})
    kw = dict(api_base=wire.url + "/v1", api_key="transport-only")

    async def run():
        if route == "image_generation":
            literllm.image_generation(prompt="a cat", model="openai/gpt-image-2", **kw)
        elif route.startswith("a"):
            r = await literllm.acompletion(model="openai/gpt-5.6", messages=MSG, stream=route.endswith("stream"), **kw)
            if route.endswith("stream"):
                async for _ in r:
                    pass
        else:
            r = literllm.completion(model="openai/gpt-5.6", messages=MSG, stream=route.endswith("stream"), **kw)
            if route.endswith("stream"):
                list(r)

    with pytest.raises(literllm.BadRequestError) as raised:
        asyncio.run(run())
    assert raised.value.response.text == _UPSTREAM_ERROR_BODY
    assert raised.value.response.json() == json.loads(_UPSTREAM_ERROR_BODY)
    assert raised.value.response.headers["x-request-id"] == "req_upstream_400"
    assert raised.value.response.headers["x-upstream-trace"] == "trace-7"


_UPSTREAM_SERVER_ERROR_BODY = (
    '{"error":{"message":"The server had an error while processing your request.","type":"server_error",'
    '"param":null,"code":null}}'
)


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize(
    ("status_code", "mapped_error"),
    ((429, literllm.RateLimitError), (500, literllm.InternalServerError),
     (502, literllm.BadGatewayError), (503, literllm.ServiceUnavailableError)),
)
@pytest.mark.parametrize("content_encoding", (None, "gzip"))
def test_retryable_error_keeps_the_decoded_upstream_body_and_its_headers(wire, stream, status_code, mapped_error, content_encoding):
    import gzip

    body = _UPSTREAM_SERVER_ERROR_BODY.encode()
    headers = {"content-type": "application/json", "x-request-id": "req_upstream_5xx",
               **({"content-encoding": content_encoding} if content_encoding else {})}
    wire.reply(status=status_code, body=gzip.compress(body) if content_encoding else body, headers=headers)

    async def run():
        r = await literllm.acompletion(model="openai/gpt-5.6", messages=MSG, stream=stream,
                                       api_base=wire.url + "/v1", api_key="transport-only")
        if stream:
            async for _ in r:
                pass

    with pytest.raises(mapped_error) as raised:
        asyncio.run(run())
    error_response = raised.value.response
    assert error_response.status_code == status_code
    assert error_response.text == _UPSTREAM_SERVER_ERROR_BODY
    assert error_response.json() == json.loads(_UPSTREAM_SERVER_ERROR_BODY)
    for k, v in headers.items():
        assert error_response.headers[k] == v


_REFUSAL_BODY = '{"error":{"message":"upstream refused","type":"upstream_refusal","param":null,"code":null}}'
_GATEWAY_TIMEOUT_BODY = (
    '{"error":{"message":"litellm.Timeout: APITimeoutError - Request timed out.","type":"invalid_request_error",'
    '"param":null,"code":"408"}}'
)
_PROVIDER_KEY = "sk-provider-secret"


@pytest.mark.parametrize(
    ("status_code", "mapped_error", "body"),
    (
        (400, literllm.BadRequestError, _REFUSAL_BODY),
        (403, literllm.PermissionDeniedError, _REFUSAL_BODY),
        (408, literllm.Timeout, _REFUSAL_BODY),
        (408, literllm.Timeout, _GATEWAY_TIMEOUT_BODY),
        (409, literllm.APIError, _REFUSAL_BODY),
        (413, literllm.APIError, _REFUSAL_BODY),
        (429, literllm.RateLimitError, _REFUSAL_BODY),
        (500, literllm.InternalServerError, _REFUSAL_BODY),
        (504, literllm.Timeout, _REFUSAL_BODY),
    ),
)
def test_mapped_error_keeps_the_upstream_body_without_the_provider_credentials(wire, status_code, mapped_error, body):
    wire.reply(status=status_code, body=body.encode(), headers={"content-type": "application/json"})
    base = wire.url + "/v1"
    with pytest.raises(mapped_error) as raised:
        literllm.completion(model="openai/gpt-5.6", messages=MSG, api_base=base, api_key=_PROVIDER_KEY)
    error_response = raised.value.response
    assert error_response.status_code == status_code
    assert error_response.text == body
    assert error_response.json() == json.loads(body)
    assert str(error_response.request.url) == f"{base}/chat/completions"
    for exposed in (error_response.request, getattr(raised.value, "request")):
        assert _PROVIDER_KEY not in str(exposed.headers)
        assert exposed.content == b""
