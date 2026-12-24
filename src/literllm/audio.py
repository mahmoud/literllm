"""``transcription`` and ``atranscription`` for Deepgram and OpenAI."""

from __future__ import annotations

import os
from datetime import datetime

from . import _http, _callbacks as callbacks
from .exceptions import APIError, BadRequestError
from .providers import credentials, resolve

STT_PARAMS = ("language", "prompt", "temperature", "response_format", "extra_headers")


def read_file(file) -> tuple:
    """``(filename, bytes, content_type)`` from any accepted ``file`` value.

    ``bytes``; a path (``str`` or ``os.PathLike``); a binary file object;
    ``(filename, bytes)``; ``(filename, bytes, content_type)``. ``filename``
    and ``content_type`` are ``None`` when the value does not carry them.
    """
    if isinstance(file, (bytes, bytearray, memoryview)):
        return None, bytes(file), None
    if isinstance(file, (str, os.PathLike)):
        with open(file, "rb") as f:
            return os.path.basename(os.fspath(file)), f.read(), None
    if isinstance(file, tuple):
        if len(file) == 2:
            return file[0], _content(file[1]), None
        if len(file) >= 3:
            return file[0], _content(file[1]), file[2]
    if hasattr(file, "read"):
        name = getattr(file, "name", None)
        return (os.path.basename(name) if isinstance(name, str) else None), file.read(), None
    raise BadRequestError(message=f"unsupported file value: {type(file).__name__}", llm_provider=None, model=None)


def _content(value):
    if hasattr(value, "read"):
        return value.read()
    return bytes(value)


def _prepare(model, file, api_key, api_base, kw, provider_params):
    provider, name, mod = resolve(model)
    if not hasattr(mod, "stt_request"):
        raise BadRequestError(message=f"{provider} has no transcription in literllm", llm_provider=provider, model=name)
    params = {k: kw[k] for k in STT_PARAMS if kw.get(k) is not None}
    params.update(provider_params)
    key, base = credentials(mod, provider, name, api_key, api_base)
    upload = read_file(file)
    req = mod.stt_request(name, upload, params, api_key=key, api_base=base)
    return provider, name, mod, params, upload, req


def _finish(provider, name, mod, payload, upload, params, headers=None):
    from . import cost

    result = mod.stt_response(name, payload, file=upload, params=params)
    result._hidden_params["response_cost"] = cost.response_cost(
        result, provider=provider, model=name, call_type="transcription"
    )
    result._hidden_params.setdefault("custom_llm_provider", provider)
    hook = getattr(mod, "hidden_headers", None)
    if hook is not None and headers is not None:
        result._hidden_params.update(hook(headers))
    return result


def _payload(resp):
    ctype = resp.headers.get("content-type", "").lower()
    if "json" in ctype:
        return resp.json()
    return resp.text


def transcription(
    model,
    file,
    *,
    api_key=None,
    api_base=None,
    timeout=None,
    language=None,
    prompt=None,
    temperature=None,
    response_format=None,
    extra_headers=None,
    metadata=None,
    **provider_params,
):
    kw = locals()
    call = callbacks.Call("transcription", model, [], metadata)
    start = datetime.now()
    try:
        provider, name, mod, params, upload, req = _prepare(model, file, api_key, api_base, kw, provider_params)
        call.bind(provider, name, params)
        resp = _http.send(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
        result = _finish(provider, name, mod, _payload(resp), upload, params, resp.headers)
    except APIError as e:
        callbacks.failure(call, e, start, datetime.now())
        raise
    callbacks.success(call, result, start, datetime.now())
    return result


async def atranscription(
    model,
    file,
    *,
    api_key=None,
    api_base=None,
    timeout=None,
    language=None,
    prompt=None,
    temperature=None,
    response_format=None,
    extra_headers=None,
    metadata=None,
    **provider_params,
):
    kw = locals()
    call = callbacks.Call("atranscription", model, [], metadata)
    start = datetime.now()
    try:
        provider, name, mod, params, upload, req = _prepare(model, file, api_key, api_base, kw, provider_params)
        call.bind(provider, name, params)
        resp = await _http.asend(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
        result = _finish(provider, name, mod, _payload(resp), upload, params, resp.headers)
    except APIError as e:
        await callbacks.afailure(call, e, start, datetime.now())
        raise
    await callbacks.asuccess(call, result, start, datetime.now())
    return result
