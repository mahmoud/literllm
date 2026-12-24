"""Streamed chat: the iterators ``completion(stream=True)`` returns, and
``stream_chunk_builder``, which rebuilds one ``ModelResponse`` from the chunks."""

from __future__ import annotations

from datetime import datetime

from . import _callbacks as callbacks
from .exceptions import APIError
from .types import ModelResponse


class _StreamBase:
    def __init__(self, lines, parser, call, start):
        self._lines = lines
        self._parser = parser
        self._call = call
        self._start = start
        self._pending = []
        self._chunks = []
        self._done = False
        self._error = None

    def _held_back(self, error) -> bool:
        """Chunks the parser still holds (``pending()``) go out before ``error`` is raised."""
        held = getattr(self._parser, "pending", None)
        chunks = held() if held is not None and self._error is None else []
        if not chunks:
            return False
        self._error = error
        self._pending.extend(chunks)
        self._lines = _raising(error, self._lines)
        return True

    def _response(self):
        response = stream_chunk_builder(self._chunks, messages=self._call.messages)
        if response is not None:
            from . import cost

            params = self._call.params
            response._hidden_params["response_cost"] = cost.response_cost(
                response,
                provider=self._call.provider,
                model=self._call.name,
                service_tier=params.get("service_tier"),
                web_search_options=params.get("web_search_options"),
            )
        return response


class _raising:
    """Lines that raise ``error`` at the next read, sync or async."""

    def __init__(self, error, lines):
        self._error = error

    def __next__(self):
        raise self._error

    async def __anext__(self):
        raise self._error


class SyncStream(_StreamBase):
    """Iterator of ``ModelResponseStream``; fires the success hook once, when exhausted."""

    def __iter__(self):
        return self

    def __next__(self):
        while not self._pending:
            if self._done:
                raise StopIteration
            try:
                try:
                    line = next(self._lines)
                except StopIteration:
                    self._pending.extend(self._parser.finish())
                    self._done = True
                    if not self._pending:
                        self._fire_success()
                        raise
                    continue
                self._pending.extend(self._parser.feed(line))
            except APIError as e:
                if self._held_back(e):
                    continue
                self._done = True
                callbacks.failure(self._call, e, self._start, datetime.now())
                raise
        chunk = self._pending.pop(0)
        chunk._hidden_params.setdefault("custom_llm_provider", self._call.provider)
        self._chunks.append(chunk)
        if self._done and not self._pending:
            self._fire_success()
        return chunk

    def _fire_success(self):
        if self._call.fired:
            return
        callbacks.success(self._call, self._response(), self._start, datetime.now())


class AsyncStream(_StreamBase):
    """Async iterator of ``ModelResponseStream``; fires the success hook once, when exhausted."""

    def __aiter__(self):
        return self

    async def __anext__(self):
        while not self._pending:
            if self._done:
                raise StopAsyncIteration
            try:
                try:
                    line = await self._lines.__anext__()
                except StopAsyncIteration:
                    self._pending.extend(self._parser.finish())
                    self._done = True
                    if not self._pending:
                        await self._fire_success()
                        raise
                    continue
                self._pending.extend(self._parser.feed(line))
            except APIError as e:
                if self._held_back(e):
                    continue
                self._done = True
                await callbacks.afailure(self._call, e, self._start, datetime.now())
                raise
        chunk = self._pending.pop(0)
        chunk._hidden_params.setdefault("custom_llm_provider", self._call.provider)
        self._chunks.append(chunk)
        if self._done and not self._pending:
            await self._fire_success()
        return chunk

    async def _fire_success(self):
        if self._call.fired:
            return
        await callbacks.asuccess(self._call, self._response(), self._start, datetime.now())


# --- stream_chunk_builder, ported from litellm's
# litellm_core_utils/streaming_chunk_builder_utils.py for one choice per stream.

_NON_TEXT_DELTA_FIELDS = (
    "tool_calls",
    "function_call",
    "reasoning_content",
    "reasoning_items",
    "thinking_blocks",
    "annotations",
    "audio",
    "images",
    "provider_specific_fields",
    "refusal",
)


def _field(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _delta(chunk):
    choices = _field(chunk, "choices") or ()
    return _field(choices[0], "delta") if choices else None


def _simple_text(chunks):
    """The streamed text when every delta carries only text, else ``None``."""
    parts = []
    for chunk in chunks:
        choices = _field(chunk, "choices") or ()
        if not choices:
            continue
        deltas = [_field(c, "delta") for c in choices]
        if any(_field(d, f) is not None for d in deltas for f in _NON_TEXT_DELTA_FIELDS):
            return None
        content = _field(deltas[0], "content")
        parts.append(content if isinstance(content, str) else "")
    return "".join(parts)


def _combined_tool_calls(chunks):
    from .types import LiteObject

    calls = {}
    customs = {}
    arguments = {}
    for chunk in chunks:
        for choice in _field(chunk, "choices") or ():
            for tc in _field(_field(choice, "delta"), "tool_calls") or ():
                if not tc:
                    continue
                key = (_field(choice, "index", 0) or 0, _field(tc, "index", 0) or 0)
                custom = _field(tc, "custom")
                if custom is not None or _field(tc, "type") == "custom":
                    # OpenAI custom tools stream ``custom.input`` fragments, not function arguments.
                    acc = customs.setdefault(key, {"id": None, "name": None, "input": []})
                    if _field(tc, "id"):
                        acc["id"] = _field(tc, "id")
                    if _field(custom, "name"):
                        acc["name"] = _field(custom, "name")
                    if _field(custom, "input"):
                        acc["input"].append(_field(custom, "input"))
                    continue
                if _field(tc, "function") is None:
                    continue
                acc = calls.setdefault(key, {"id": None, "type": None, "name": None, "psf": None})
                if _field(tc, "id"):
                    acc["id"] = tc["id"] if isinstance(tc, dict) else tc.id
                if _field(tc, "type"):
                    acc["type"] = _field(tc, "type")
                fn = _field(tc, "function")
                if _field(fn, "name"):
                    acc["name"] = _field(fn, "name")
                fields = _field(tc, "provider_specific_fields") or _field(fn, "provider_specific_fields")
                if fields:
                    acc["psf"] = {**(acc["psf"] or {}), **fields} if isinstance(fields, dict) else dict(acc["psf"] or {})
                if _field(fn, "arguments"):
                    arguments.setdefault(key, []).append(_field(fn, "arguments"))
    out = []
    for key in sorted(calls.keys() | customs.keys()):
        if key in customs:
            acc = customs[key]
            if acc["id"]:
                custom = LiteObject(name=acc["name"], input="".join(acc["input"]))
                out.append({"id": acc["id"], "type": "custom", "custom": custom})
            continue
        acc = calls[key]
        if not (acc["id"] and acc["name"]):
            continue
        call = {
            "id": acc["id"],
            "type": acc["type"] or "function",
            "function": {"name": acc["name"], "arguments": "".join(arguments.get(key, ())) or "{}"},
        }
        if acc["psf"]:
            call["provider_specific_fields"] = dict(acc["psf"])
        out.append(call)
    return out


def _combined_thinking(chunks):
    blocks, text, signature = [], [], None

    def flush():
        nonlocal text, signature
        if signature:
            blocks.append({"type": "thinking", "thinking": "".join(text), "signature": signature})
        text, signature = [], None

    for chunk in chunks:
        for choice in _field(chunk, "choices") or ():
            thinking = _field(_field(choice, "delta"), "thinking_blocks")
            if not (thinking and isinstance(thinking, list)):
                continue
            for block in thinking:
                if _field(block, "type") == "redacted_thinking":
                    flush()
                    if _field(block, "data"):
                        blocks.append({"type": "redacted_thinking", "data": _field(block, "data")})
                    continue
                if _field(block, "thinking"):
                    text.append(_field(block, "thinking"))
                if _field(block, "signature"):
                    signature = _field(block, "signature")
                    flush()
    flush()
    return blocks or None


def _joined(chunks, key):
    return "".join(
        part
        for chunk in chunks
        for choice in _field(chunk, "choices") or ()
        if (part := _field(_field(choice, "delta"), key)) is not None
    )


def _with(chunks, key):
    return [c for c in chunks if _field(_delta(c), key) is not None]


def _message_fields(chunks):
    """``_assembled_message_fields``: what the deltas add to the message."""
    fields = {}
    if [c for c in chunks if any(_field(_field(ch, "delta"), "tool_calls") is not None for ch in _field(c, "choices") or ())]:
        fields["content"] = None
        fields["tool_calls"] = _combined_tool_calls(chunks)
    content = _with(chunks, "content")
    if content:
        fields["content"] = _joined(content, "content")
    thinking = _with(chunks, "thinking_blocks")
    if thinking:
        fields["thinking_blocks"] = _combined_thinking(thinking)
    reasoning = _with(chunks, "reasoning_content")
    if reasoning:
        fields["reasoning_content"] = _joined(reasoning, "reasoning_content")
    refusal = "".join(_field(_delta(c), "refusal") or "" for c in chunks)
    if refusal:
        fields["refusal"] = refusal
    annotations = [a for c in _with(chunks, "annotations") for a in _field(_delta(c), "annotations")]
    if annotations:
        fields["annotations"] = annotations
    images = [i for c in _with(chunks, "images") for i in _field(_delta(c), "images")]
    if images:
        fields["images"] = images
    reasoning_items = [
        item for c in chunks if isinstance(items := _field(_delta(c), "reasoning_items"), list) for item in items
    ]
    if reasoning_items:
        fields["reasoning_items"] = reasoning_items
    provider = [f for c in _with(chunks, "provider_specific_fields") if isinstance(f := _field(_delta(c), "provider_specific_fields"), dict)]
    citations = [f["citation"] for f in provider if f.get("citation") is not None]
    combined = {"citations": citations} if citations else {}
    for f in provider:
        for k, v in f.items():
            if k == "thought_signatures" and isinstance(v, list):
                combined[k] = [*combined.get(k, []), *v]
            elif k != "citation":
                combined[k] = v
    if combined:
        fields["provider_specific_fields"] = combined
    return fields


def _usage_of(chunk):
    usage = _field(chunk, "usage")
    if usage is None:
        # Without include_usage, a provider stream may keep usage only here (as litellm's does).
        usage = (getattr(chunk, "_hidden_params", None) or {}).get("usage")
    if isinstance(usage, dict):
        from .types import Usage

        return Usage(**usage)
    return usage


def _usage(chunks, reasoning_tokens):
    """``ChunkProcessor.calculate_usage``, from the chunks that carry usage.

    litellm counts the prompt, the completion and streamed reasoning text with
    tiktoken when no chunk reports them; literllm has no tokenizer, so those
    counts stay 0 (prompt, completion) or unset (reasoning).
    """
    from .types import Usage

    prompt_tokens = completion_tokens = None
    cache_write = cache_read = None
    server_tool_use = web_search = maps = None
    ctd = ptd = write_details = cost = None
    geo = speed = None
    for chunk in chunks:
        u = _usage_of(chunk)
        if u is None:
            continue
        pt = _field(u, "prompt_tokens") or 0
        ct = _field(u, "completion_tokens") or 0
        cw = _field(u, "cache_creation_input_tokens")
        cr = _field(u, "cache_read_input_tokens")
        if pt > 0 or prompt_tokens is None:
            prompt_tokens = pt
        if ct > 0 or completion_tokens is None:
            completion_tokens = ct
        prompt_side = pt > 0 or (cw or 0) > 0 or (cr or 0) > 0
        if cw is not None and (prompt_side or cache_write is None):
            cache_write = cw
        if cr is not None and (prompt_side or cache_read is None):
            cache_read = cr
        if _field(u, "completion_tokens_details") is not None:
            ctd = _field(u, "completion_tokens_details")
        if _field(u, "server_tool_use") is not None:
            server_tool_use = _field(u, "server_tool_use")
        chunk_ptd = _field(u, "prompt_tokens_details")
        if chunk_ptd is not None:
            if _field(chunk_ptd, "web_search_requests") is not None:
                web_search = _field(chunk_ptd, "web_search_requests")
            if _field(chunk_ptd, "google_maps_grounding_requests") is not None:
                maps = _field(chunk_ptd, "google_maps_grounding_requests")
            ptd = chunk_ptd
            if _field(chunk_ptd, "cache_creation_token_details") is not None:
                write_details = _field(chunk_ptd, "cache_creation_token_details")
        if _field(u, "cost") is not None:
            cost = _field(u, "cost")
        if isinstance(_field(u, "inference_geo"), str):
            geo = u.inference_geo if not isinstance(u, dict) else u["inference_geo"]
        if isinstance(_field(u, "speed"), str):
            speed = _field(u, "speed")

    prompt = prompt_tokens or 0
    completion = completion_tokens if completion_tokens is not None else (reasoning_tokens or 0)
    ctd = _plain(ctd)
    if reasoning_tokens is not None:
        capped = min(max(0, reasoning_tokens), completion)
        if ctd is None:
            ctd = {"reasoning_tokens": capped, "text_tokens": completion - capped}
        elif ctd.get("reasoning_tokens") is None:
            ctd["reasoning_tokens"] = capped
            if ctd.get("text_tokens") is None:
                ctd["text_tokens"] = completion - capped
    ptd = _plain(ptd)
    if ptd is not None and write_details is not None and ptd.get("cache_creation_token_details") is None:
        ptd["cache_creation_token_details"] = _plain(write_details)
    if ptd is not None and isinstance(ptd.get("cache_creation_token_details"), dict):
        from .types import LiteObject

        ptd["cache_creation_token_details"] = LiteObject(**ptd["cache_creation_token_details"])
    if web_search is not None or maps is not None:
        ptd = ptd or {}
        if web_search is not None:
            ptd["web_search_requests"] = web_search
        if maps is not None:
            ptd["google_maps_grounding_requests"] = maps
    fields = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": ptd,
        "completion_tokens_details": ctd,
    }
    if server_tool_use is not None:
        fields["server_tool_use"] = _plain(server_tool_use)
    if cost is not None:
        fields["cost"] = cost
    if cache_write is not None:
        fields["cache_creation_input_tokens"] = cache_write
    if cache_read is not None:
        fields["cache_read_input_tokens"] = cache_read
    if geo is not None:
        fields["inference_geo"] = geo
    if speed is not None:
        fields["speed"] = speed
    return Usage(**fields)


def _plain(value):
    if value is None or isinstance(value, dict):
        return dict(value) if value is not None else None
    return value.model_dump()


def _hidden(chunk):
    hidden = chunk.get("_hidden_params") if isinstance(chunk, dict) else getattr(chunk, "_hidden_params", None)
    return hidden if isinstance(hidden, dict) else None


def _first_hidden(chunks, key):
    return next(
        (v for c in chunks if (h := _hidden(c)) is not None and isinstance(v := h.get(key), str) and v),
        None,
    )


def stream_chunk_builder(chunks, messages=None):
    """One ``ModelResponse`` from streamed chunks, or ``None`` for no chunks."""
    if chunks is None:
        raise APIError(
            status_code=500,
            message="Error building chunks for logging/streaming usage calculation",
            llm_provider="",
            model="",
        )
    if not chunks:
        return None
    chunks = list(chunks)
    first_hidden = _hidden(chunks[0]) or {}
    if first_hidden.get("created_at"):
        # ChunkProcessor._sort_chunks: snapshots may arrive out of order.
        chunks.sort(key=lambda c: (_hidden(c) or {}).get("created_at", float("inf")))
    first = chunks[0]
    first_model = _field(first, "model")
    model = next((m for c in chunks if (m := _field(c, "model")) and m != first_model), first_model)
    role = "assistant"
    first_choice = next((_field(c, "choices")[0] for c in chunks if _field(c, "choices")), None)
    if isinstance(_field(_field(first_choice, "delta"), "role"), str) and _field(_field(first_choice, "delta"), "role"):
        role = _field(_field(first_choice, "delta"), "role")
    finish_reason = "stop"
    for chunk in chunks:
        choices = _field(chunk, "choices") or ()
        if choices and _field(choices[0], "finish_reason") is not None:
            finish_reason = _field(choices[0], "finish_reason")
    choice = {"index": 0, "finish_reason": finish_reason}
    choice_fields = [f for c in chunks if (cs := _field(c, "choices")) and (f := _field(cs[0], "provider_specific_fields"))]
    if choice_fields:
        choice["provider_specific_fields"] = dict(choice_fields[-1])
    message = {"role": role, "content": ""}

    simple = _simple_text(chunks)
    if simple is not None:
        if simple:
            message["content"] = simple
        reasoning_tokens = 0
    else:
        message.update(_message_fields(chunks))
        # litellm counts streamed reasoning text with tiktoken here; see _usage.
        reasoning_tokens = None
    choice["message"] = message

    response = ModelResponse(
        id=next((i for c in chunks if (i := _field(c, "id"))), ""),
        object=_field(first, "object"),
        created=_field(first, "created"),
        model=model,
        system_fingerprint=_field(first, "system_fingerprint"),
        choices=[choice],
        usage=_usage(chunks, reasoning_tokens),
    )
    tier = next((t for c in reversed(chunks) if isinstance(t := _field(c, "service_tier"), str) and t), None)
    if tier is not None:
        response.service_tier = tier
    hidden = _hidden(first)
    if hidden is not None:
        response._hidden_params.update((k, v) for k, v in hidden.items() if k != "response_cost")
    for key in ("provider_response_model", "upstream_provider"):
        value = _first_hidden(chunks, key)
        if value is not None:
            response._hidden_params[key] = value
    # The last chunk's provider metadata (litellm: hidden provider_specific_fields).
    last_fields = next(
        (h["provider_specific_fields"] for c in reversed(chunks) if (h := _hidden(c)) and "provider_specific_fields" in h),
        None,
    )
    if last_fields is not None:
        response._hidden_params.setdefault("provider_specific_fields", {}).update(last_fields)
    return response
