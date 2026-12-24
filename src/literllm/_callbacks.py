"""``literllm.callbacks``: one list, four hooks, PostHog by name (D7).

After every call (success or failure) each entry of ``literllm.callbacks``
gets the hook for that outcome: the sync entry points call
``log_success_event``/``log_failure_event``, the async ones
``async_log_success_event``/``async_log_failure_event``. The string
``"posthog"`` resolves to one process-wide ``PostHogLogger``. A hook that
raises is logged and never fails the call; an empty list does no work.
"""

from __future__ import annotations

import logging
import uuid

log = logging.getLogger("literllm")


class CustomLogger:
    """Base class for a callback; override the hooks you need."""

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        pass

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        pass

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        pass

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        pass


class Call:
    """What a hook needs to know about one call, filled in as the call proceeds."""

    def __init__(self, call_type, model, messages, metadata):
        self.call_type = call_type
        self.model = model
        self.messages = messages
        self.metadata = metadata
        self.provider = None
        self.name = model
        self.params = {}
        self.fired = False
        self.id = str(uuid.uuid4())

    def bind(self, provider, name, params):
        self.provider = provider
        self.name = name
        self.params = params


_posthog = None


def _loggers() -> list:
    import literllm

    entries = literllm.callbacks
    if not entries:
        return []
    out = []
    for entry in entries:
        if entry == "posthog":
            global _posthog
            if _posthog is None:
                from .integrations.posthog import PostHogLogger

                _posthog = PostHogLogger()
            out.append(_posthog)
        elif isinstance(entry, str):
            log.warning("literllm: unknown callback %r ignored; only 'posthog' is built in", entry)
        else:
            out.append(entry)
    return out


def _usage_counts(response):
    usage = response.get("usage") if response is not None else None
    if usage is None:
        return 0, 0, 0
    return usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0, usage.get("total_tokens") or 0


def standard_logging_object(call: Call, response, error, start, end) -> dict:
    """The fields of litellm's ``StandardLoggingPayload`` that literllm fills,
    built as litellm builds them: the provider's response id when there is
    one, ``{}`` and zero counts on failure, the usage under
    ``metadata["usage_object"]``."""
    prompt, completion, total = _usage_counts(response)
    cost = response._hidden_params.get("response_cost") if response is not None else None
    usage = response.get("usage") if response is not None else None
    metadata = {}
    if usage is not None:
        metadata["usage_object"] = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
    return {
        "id": (response.get("id") if response is not None and error is None else None) or call.id,
        "trace_id": call.id,
        "call_type": call.call_type,
        "status": "failure" if error is not None else "success",
        "model": call.name,
        "custom_llm_provider": call.provider,
        "messages": call.messages,
        "response": response.model_dump() if response is not None and error is None else {},
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "response_cost": cost or 0.0,
        "response_time": (end - start).total_seconds(),
        "error_str": str(error) if error is not None else None,
        "metadata": metadata,
        "startTime": start.timestamp(),
        "endTime": end.timestamp(),
    }


def _kwargs(call: Call, response, error, start, end) -> dict:
    slo = standard_logging_object(call, response, error, start, end)
    return {
        "model": call.name,
        "messages": call.messages,
        "litellm_params": {"metadata": call.metadata or {}},
        "standard_logging_object": slo,
        "response_cost": slo["response_cost"],
    }


def _each(loggers, hook, args):
    kwargs, response_obj, start_time, end_time = args
    for logger in loggers:
        try:
            getattr(logger, hook)(kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time)
        except Exception:
            log.exception("literllm: callback %r raised in %s", logger, hook)


async def _aeach(loggers, hook, args):
    kwargs, response_obj, start_time, end_time = args
    for logger in loggers:
        try:
            await getattr(logger, hook)(
                kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time
            )
        except Exception:
            log.exception("literllm: callback %r raised in %s", logger, hook)


def success(call: Call, response, start, end):
    call.fired = True
    loggers = _loggers()
    if loggers:
        _each(loggers, "log_success_event", (_kwargs(call, response, None, start, end), response, start, end))


def _failed_reply(call: Call, error):
    """The reply a provider attached to ``error`` (``error.response``), priced, so the failure log bills its tokens."""
    from .types import ModelResponse

    reply = getattr(error, "response", None)
    if not isinstance(reply, ModelResponse):
        return None
    from . import cost

    params = call.params or {}
    reply._hidden_params["response_cost"] = cost.response_cost(
        reply, provider=call.provider, model=call.name, service_tier=params.get("service_tier"),
        web_search_options=params.get("web_search_options"),
    )
    return reply


def failure(call: Call, error, start, end):
    call.fired = True
    loggers = _loggers()
    if loggers:
        reply = _failed_reply(call, error)
        _each(loggers, "log_failure_event", (_kwargs(call, reply, error, start, end), error, start, end))


async def asuccess(call: Call, response, start, end):
    call.fired = True
    loggers = _loggers()
    if loggers:
        await _aeach(
            loggers, "async_log_success_event", (_kwargs(call, response, None, start, end), response, start, end)
        )


async def afailure(call: Call, error, start, end):
    call.fired = True
    loggers = _loggers()
    if loggers:
        reply = _failed_reply(call, error)
        await _aeach(loggers, "async_log_failure_event", (_kwargs(call, reply, error, start, end), error, start, end))
