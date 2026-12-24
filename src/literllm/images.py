"""``image_generation`` and ``aimage_generation`` for Gemini and OpenAI."""

from __future__ import annotations

from datetime import datetime

from . import _http, _callbacks as callbacks
from .exceptions import APIError, BadRequestError
from .providers import credentials, resolve

IMAGE_PARAMS = ("n", "size", "quality", "extra_headers")


def _prepare(prompt, model, api_key, api_base, kw, provider_params):
    provider, name, mod = resolve(model)
    if not hasattr(mod, "image_request"):
        raise BadRequestError(message=f"{provider} has no image generation in literllm", llm_provider=provider, model=name)
    params = {k: kw[k] for k in IMAGE_PARAMS if kw.get(k) is not None}
    params.update(provider_params)
    key, base = credentials(mod, provider, name, api_key, api_base)
    req = mod.image_request(name, prompt, params, api_key=key, api_base=base)
    return provider, name, mod, params, req


def _finish(provider, name, mod, payload, params, headers=None):
    from . import cost

    result = mod.image_response(name, payload, params=params)
    result._hidden_params["response_cost"] = cost.response_cost(
        result, provider=provider, model=name, call_type="image_generation"
    )
    result._hidden_params.setdefault("custom_llm_provider", provider)
    hook = getattr(mod, "hidden_headers", None)
    if hook is not None and headers is not None:
        result._hidden_params.update(hook(headers))
    return result


def image_generation(
    prompt,
    model,
    *,
    api_key=None,
    api_base=None,
    timeout=None,
    n=None,
    size=None,
    quality=None,
    extra_headers=None,
    metadata=None,
    **provider_params,
):
    kw = locals()
    call = callbacks.Call("image_generation", model, [], metadata)
    start = datetime.now()
    try:
        provider, name, mod, params, req = _prepare(prompt, model, api_key, api_base, kw, provider_params)
        call.bind(provider, name, params)
        resp = _http.send(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
        result = _finish(provider, name, mod, resp.json(), params, resp.headers)
    except APIError as e:
        callbacks.failure(call, e, start, datetime.now())
        raise
    callbacks.success(call, result, start, datetime.now())
    return result


async def aimage_generation(
    prompt,
    model,
    *,
    api_key=None,
    api_base=None,
    timeout=None,
    n=None,
    size=None,
    quality=None,
    extra_headers=None,
    metadata=None,
    **provider_params,
):
    kw = locals()
    call = callbacks.Call("aimage_generation", model, [], metadata)
    start = datetime.now()
    try:
        provider, name, mod, params, req = _prepare(prompt, model, api_key, api_base, kw, provider_params)
        call.bind(provider, name, params)
        resp = await _http.asend(req, provider=provider, model=name, timeout=timeout, error_for=mod.error_for)
        result = _finish(provider, name, mod, resp.json(), params, resp.headers)
    except APIError as e:
        await callbacks.afailure(call, e, start, datetime.now())
        raise
    await callbacks.asuccess(call, result, start, datetime.now())
    return result
