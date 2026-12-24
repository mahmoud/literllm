"""Response objects with litellm's names and fields, as plain classes (D4).

Every object gives attribute access, ``obj["k"]``, ``obj.get("k", default)``,
``"k" in obj`` and ``model_dump()``. A field litellm leaves off its pydantic
model when it is empty (``reasoning_content``, ``thinking_blocks``,
``server_tool_use`` ...) is left off here too: ``obj.get("k")`` is ``None``
and ``model_dump()`` omits it.
"""

from __future__ import annotations

import time
import uuid


class LiteObject:
    """Attribute bag with mapping-style access and a recursive ``model_dump``."""

    def __init__(self, **fields):
        for k, v in fields.items():
            setattr(self, k, v)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def __contains__(self, key):
        return hasattr(self, key)

    def __eq__(self, other):
        if isinstance(other, LiteObject):
            return self.model_dump() == other.model_dump()
        if isinstance(other, dict):
            return self.model_dump() == other
        return NotImplemented

    __hash__ = None

    def __iter__(self):
        # pydantic's BaseModel.__iter__: (name, value) pairs with nested objects
        # left as objects, so dict(usage)["completion_tokens_details"].reasoning_tokens works.
        return ((k, v) for k, v in self.__dict__.items() if not k.startswith("_"))

    def model_dump(self, exclude_none=False) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            v = _dump(v, exclude_none)
            if exclude_none and v is None:
                continue
            out[k] = v
        return out

    def dict(self):
        return self.model_dump()

    def json(self, **kwargs):
        return self.model_dump()

    def __repr__(self):
        body = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items() if not k.startswith("_"))
        return f"{type(self).__name__}({body})"


def _dump(v, exclude_none=False):
    if isinstance(v, LiteObject):
        return v.model_dump(exclude_none)
    if isinstance(v, list):
        return [_dump(x, exclude_none) for x in v]
    if isinstance(v, dict):
        return {k: _dump(x, exclude_none) for k, x in v.items()}
    return v


def _as(cls, value):
    if value is None or isinstance(value, cls):
        return value
    if isinstance(value, LiteObject):
        return cls(**value.model_dump())
    return cls(**value)


def _set_optional(obj, **fields):
    for k, v in fields.items():
        if v is not None:
            setattr(obj, k, v)


class Function(LiteObject):
    def __init__(self, arguments=None, name=None, **params):
        if isinstance(arguments, dict):
            import json

            arguments = json.dumps(arguments)
        super().__init__(arguments=arguments if arguments is not None else "", name=name, **params)


class ChatCompletionMessageToolCall(LiteObject):
    def __init__(self, function=None, id=None, type=None, **params):
        if id is None:
            id = f"call_{uuid.uuid4()}"
        if type == "custom" or "custom" in params:
            super().__init__(id=id, type="custom", **params)
            return
        super().__init__(function=_as(Function, function) or Function(), id=id, type=type or "function", **params)


class ChatCompletionDeltaToolCall(LiteObject):
    def __init__(self, id=None, function=None, type=None, index=0, **params):
        super().__init__(id=id, function=_as(Function, function) or Function(), type=type, index=index, **params)


class Message(LiteObject):
    def __init__(
        self,
        content=None,
        role="assistant",
        function_call=None,
        tool_calls=None,
        audio=None,
        images=None,
        provider_specific_fields=None,
        reasoning_content=None,
        thinking_blocks=None,
        annotations=None,
        **params,
    ):
        super().__init__(
            content=content,
            role=role or "assistant",
            tool_calls=[_as(ChatCompletionMessageToolCall, t) for t in tool_calls] if tool_calls else None,
            function_call=_as(Function, function_call),
        )
        _set_optional(
            self,
            audio=audio,
            images=images,
            reasoning_content=reasoning_content,
            thinking_blocks=thinking_blocks,
            annotations=annotations,
        )
        self.provider_specific_fields = provider_specific_fields
        for k, v in params.items():
            setattr(self, k, v)


class Delta(LiteObject):
    def __init__(
        self,
        content=None,
        role=None,
        function_call=None,
        tool_calls=None,
        audio=None,
        images=None,
        reasoning_content=None,
        thinking_blocks=None,
        annotations=None,
        provider_specific_fields=None,
        **params,
    ):
        super().__init__(
            content=content,
            role=role,
            function_call=_as(Function, function_call),
            tool_calls=[_as(ChatCompletionDeltaToolCall, t) for t in tool_calls] if tool_calls else None,
        )
        _set_optional(
            self,
            audio=audio,
            images=images,
            reasoning_content=reasoning_content,
            thinking_blocks=thinking_blocks,
            annotations=annotations,
        )
        self.provider_specific_fields = provider_specific_fields
        for k, v in params.items():
            setattr(self, k, v)


class Choices(LiteObject):
    def __init__(self, finish_reason=None, index=0, message=None, logprobs=None, **params):
        super().__init__(
            finish_reason=finish_reason or "stop",
            index=index,
            message=_as(Message, message) or Message(),
            **params,
        )
        if logprobs is not None:
            self.logprobs = logprobs


class StreamingChoices(LiteObject):
    def __init__(self, finish_reason=None, index=0, delta=None, logprobs=None, **params):
        super().__init__(finish_reason=finish_reason, index=index, delta=_as(Delta, delta) or Delta(), **params)
        if logprobs is not None:
            self.logprobs = logprobs


class PromptTokensDetails(LiteObject):
    def __init__(self, audio_tokens=None, cached_tokens=None, text_tokens=None, image_tokens=None, **params):
        # litellm's wrapper keeps cache_write_tokens and cache_creation_tokens as one count.
        write = params.get("cache_write_tokens")
        creation = params.get("cache_creation_tokens")
        if write is not None and creation is None:
            params["cache_creation_tokens"] = write
        elif creation is not None and write is None:
            params["cache_write_tokens"] = creation
        super().__init__(
            audio_tokens=audio_tokens,
            cached_tokens=cached_tokens,
            text_tokens=text_tokens,
            image_tokens=image_tokens,
            **params,
        )


class CompletionTokensDetails(LiteObject):
    def __init__(
        self,
        accepted_prediction_tokens=None,
        audio_tokens=None,
        reasoning_tokens=None,
        rejected_prediction_tokens=None,
        text_tokens=None,
        image_tokens=None,
        **params,
    ):
        super().__init__(
            accepted_prediction_tokens=accepted_prediction_tokens,
            audio_tokens=audio_tokens,
            reasoning_tokens=reasoning_tokens,
            rejected_prediction_tokens=rejected_prediction_tokens,
            text_tokens=text_tokens,
            image_tokens=image_tokens,
            **params,
        )


class ServerToolUse(LiteObject):
    def __init__(self, web_search_requests=None, tool_search_requests=None, browser_open_requests=None, **params):
        super().__init__(
            web_search_requests=web_search_requests,
            tool_search_requests=tool_search_requests,
            browser_open_requests=browser_open_requests,
            **params,
        )


class Usage(LiteObject):
    """Token counts, as litellm's ``Usage``: Anthropic's cache counts fold into
    ``prompt_tokens_details`` and ``reasoning_tokens`` into
    ``completion_tokens_details``."""

    def __init__(
        self,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        reasoning_tokens=None,
        prompt_tokens_details=None,
        completion_tokens_details=None,
        server_tool_use=None,
        cost=None,
        **params,
    ):
        ctd = _as(CompletionTokensDetails, completion_tokens_details) if completion_tokens_details else None
        if reasoning_tokens:
            if ctd is None:
                ctd = CompletionTokensDetails()
            if ctd.reasoning_tokens is None:
                ctd.reasoning_tokens = reasoning_tokens
            if ctd.text_tokens is None and completion_tokens is not None:
                text = completion_tokens - reasoning_tokens
                if ctd.image_tokens:
                    text -= ctd.image_tokens
                if ctd.audio_tokens:
                    text -= ctd.audio_tokens
                ctd.text_tokens = max(0, text)
        ptd = _as(PromptTokensDetails, prompt_tokens_details) if prompt_tokens_details else None
        cache_read = params.get("cache_read_input_tokens")
        cache_write = params.get("cache_creation_input_tokens")
        if isinstance(cache_read, int):
            if ptd is None:
                ptd = PromptTokensDetails(cached_tokens=cache_read)
            else:
                ptd.cached_tokens = cache_read
        if isinstance(cache_write, int):
            if ptd is None:
                ptd = PromptTokensDetails(cache_write_tokens=cache_write, cache_creation_tokens=cache_write)
            else:
                ptd.cache_write_tokens = cache_write
                ptd.cache_creation_tokens = cache_write
        super().__init__(
            completion_tokens=completion_tokens or 0,
            prompt_tokens=prompt_tokens or 0,
            total_tokens=total_tokens or 0,
            completion_tokens_details=ctd,
            prompt_tokens_details=ptd,
        )
        if server_tool_use is not None:
            self.server_tool_use = _as(ServerToolUse, server_tool_use)
        if cost is not None:
            self.cost = cost
        self._cache_creation_input_tokens = cache_write if isinstance(cache_write, int) else 0
        self._cache_read_input_tokens = cache_read if isinstance(cache_read, int) else 0
        for k, v in params.items():
            setattr(self, k, v)


def _chat_id():
    return f"chatcmpl-{uuid.uuid4()}"


class ModelResponse(LiteObject):
    def __init__(
        self,
        id=None,
        choices=None,
        created=None,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        usage=None,
        hidden_params=None,
        **params,
    ):
        super().__init__(
            id=id or _chat_id(),
            created=created or int(time.time()),
            model=model,
            object=object,
            system_fingerprint=system_fingerprint,
            choices=[_as(Choices, c) for c in choices] if choices is not None else [Choices()],
        )
        self.usage = _as(Usage, usage) if usage is not None else Usage()
        self._hidden_params = dict(hidden_params or {})
        self._hidden_params.setdefault("response_cost", None)
        for k, v in params.items():
            setattr(self, k, v)


class ModelResponseStream(LiteObject):
    def __init__(
        self,
        id=None,
        choices=None,
        created=None,
        model=None,
        object="chat.completion.chunk",
        system_fingerprint=None,
        usage=None,
        provider_specific_fields=None,
        **params,
    ):
        super().__init__(
            id=id or _chat_id(),
            created=created or int(time.time()),
            model=model,
            object=object,
            system_fingerprint=system_fingerprint,
            choices=[_as(StreamingChoices, c) for c in choices] if choices is not None else [StreamingChoices()],
        )
        if usage is not None:
            self.usage = _as(Usage, usage)
        if provider_specific_fields is not None:
            self.provider_specific_fields = provider_specific_fields
        self._hidden_params = {}
        for k, v in params.items():
            setattr(self, k, v)


class TranscriptionResponse(LiteObject):
    def __init__(self, text=None, usage=None, **params):
        super().__init__(text=text, **params)
        if usage is not None:
            self.usage = usage
        self._hidden_params = {"response_cost": None}


class ImageObject(LiteObject):
    def __init__(self, b64_json=None, url=None, revised_prompt=None, **params):
        super().__init__(b64_json=b64_json, url=url, revised_prompt=revised_prompt, **params)


class ImageResponse(LiteObject):
    def __init__(self, created=None, data=None, usage=None, **params):
        super().__init__(
            created=created or int(time.time()),
            data=[_as(ImageObject, d) for d in data] if data else [],
            usage=_as(LiteObject, usage) if isinstance(usage, dict) else usage,
            **params,
        )
        self._hidden_params = {"response_cost": None}


__all__ = [
    "ChatCompletionDeltaToolCall",
    "ChatCompletionMessageToolCall",
    "Choices",
    "CompletionTokensDetails",
    "Delta",
    "Function",
    "ImageObject",
    "ImageResponse",
    "LiteObject",
    "Message",
    "ModelResponse",
    "ModelResponseStream",
    "PromptTokensDetails",
    "ServerToolUse",
    "StreamingChoices",
    "TranscriptionResponse",
    "Usage",
]
