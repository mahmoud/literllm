"""``completion`` and ``acompletion``: one fixed keyword list (D6)."""

from __future__ import annotations

from datetime import datetime

from . import _http, _callbacks as callbacks
from ._models import check_params
from .exceptions import APIError
from .providers import credentials, resolve

# The keywords forwarded to the provider module, in signature order.
CHAT_PARAMS = (
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "response_format",
    "tools",
    "tool_choice",
    "reasoning_effort",
    "service_tier",
    "web_search_options",
    "stream",
    "stream_options",
    "extra_headers",
)


def _prepare(model, messages, api_key, api_base, kw):
    provider, name, mod = resolve(model)
    params = {k: kw[k] for k in CHAT_PARAMS if kw.get(k) is not None}
    if not params.get("stream"):
        params.pop("stream", None)
    response_format = params.get("response_format")
    if response_format is not None and not isinstance(response_format, dict):
        # A pydantic model class, as litellm's get_optional_params converts it.
        params["response_format"] = mod.response_format_from_class(response_format)
    check_params(mod, provider, name, params)
    if kw.get("metadata") is not None:
        # Providers read what they forward (Anthropic sends metadata.user_id, as litellm does).
        params["metadata"] = kw["metadata"]
    key, base = credentials(mod, provider, name, api_key, api_base)
    req = mod.chat_request(name, messages, params, api_key=key, api_base=base, stream=bool(params.get("stream")))
    return provider, name, mod, params, req


def _finish(provider, name, result, params):
    from . import cost

    result._hidden_params["response_cost"] = cost.response_cost(
        result,
        provider=provider,
        model=name,
        service_tier=params.get("service_tier"),
        web_search_options=params.get("web_search_options"),
    )
    result._hidden_params.setdefault("custom_llm_provider", provider)
    return result


def _hidden_headers(mod, result, resp):
    """The provider's ``_hidden_params`` entries from the reply headers, where it records them,
    and whatever else it reads off them (``apply_response_headers``)."""
    hook = getattr(mod, "hidden_headers", None)
    if hook is not None and resp is not None:
        result._hidden_params.update(hook(resp.headers))
    apply = getattr(mod, "apply_response_headers", None)
    if apply is not None and resp is not None:
        apply(result, resp.headers)


def _stream_parser(mod, name, messages, params, resp):
    parser = mod.ChatStream(name, messages=messages, params=params)
    if resp is not None and hasattr(parser, "headers"):
        parser.headers = resp.headers
    return parser


def _recovered(mod, exc, name, *, stream):
    """A reply the provider synthesizes for an error litellm turns into one
    (OpenAI's output-limit 400), else ``None``."""
    hook = getattr(mod, "output_limit_payload", None)
    return hook(exc, name, stream=stream) if hook is not None else None


async def _aiter(items):
    for item in items:
        yield item


def completion(
    model,
    messages,
    *,
    api_key=None,
    api_base=None,
    timeout=None,
    max_tokens=None,
    max_completion_tokens=None,
    temperature=None,
    top_p=None,
    stop=None,
    response_format=None,
    tools=None,
    tool_choice=None,
    reasoning_effort=None,
    service_tier=None,
    web_search_options=None,
    stream=False,
    stream_options=None,
    extra_headers=None,
    metadata=None,
):
    kw = locals()
    call = callbacks.Call("completion", model, messages, metadata)
    start = datetime.now()
    try:
        provider, name, mod, params, req = _prepare(model, messages, api_key, api_base, kw)
        call.bind(provider, name, params)
        if params.get("stream"):
            from ._stream import SyncStream

            try:
                resp = _http.open_stream(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
                lines = _http.lines(resp, provider=provider, model=name)
            except APIError as e:
                resp = None
                lines = _recovered(mod, e, name, stream=True)
                if lines is None:
                    raise
                lines = iter(lines)
            return SyncStream(lines, _stream_parser(mod, name, messages, params, resp), call, start)
        try:
            resp = _http.send(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
            payload = resp.json()
        except APIError as e:
            resp = None
            payload = _recovered(mod, e, name, stream=False)
            if payload is None:
                raise
        result = _finish(provider, name, mod.chat_response(name, payload, messages=messages, params=params), params)
        _hidden_headers(mod, result, resp)
    except APIError as e:
        callbacks.failure(call, e, start, datetime.now())
        raise
    callbacks.success(call, result, start, datetime.now())
    return result


async def acompletion(
    model,
    messages,
    *,
    api_key=None,
    api_base=None,
    timeout=None,
    max_tokens=None,
    max_completion_tokens=None,
    temperature=None,
    top_p=None,
    stop=None,
    response_format=None,
    tools=None,
    tool_choice=None,
    reasoning_effort=None,
    service_tier=None,
    web_search_options=None,
    stream=False,
    stream_options=None,
    extra_headers=None,
    metadata=None,
):
    kw = locals()
    call = callbacks.Call("acompletion", model, messages, metadata)
    start = datetime.now()
    try:
        provider, name, mod, params, req = _prepare(model, messages, api_key, api_base, kw)
        call.bind(provider, name, params)
        if params.get("stream"):
            from ._stream import AsyncStream

            try:
                resp = await _http.aopen_stream(
                    req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for
                )
                lines = _http.alines(resp, provider=provider, model=name)
            except APIError as e:
                resp = None
                recovered = _recovered(mod, e, name, stream=True)
                if recovered is None:
                    raise
                lines = _aiter(recovered)
            return AsyncStream(lines, _stream_parser(mod, name, messages, params, resp), call, start)
        try:
            resp = await _http.asend(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
            payload = resp.json()
        except APIError as e:
            resp = None
            payload = _recovered(mod, e, name, stream=False)
            if payload is None:
                raise
        result = _finish(provider, name, mod.chat_response(name, payload, messages=messages, params=params), params)
        _hidden_headers(mod, result, resp)
    except APIError as e:
        await callbacks.afailure(call, e, start, datetime.now())
        raise
    await callbacks.asuccess(call, result, start, datetime.now())
    return result
