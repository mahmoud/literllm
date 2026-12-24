"""The one HTTP path every call takes: httpx, no retries (D2).

One lazily created ``httpx.Client`` per process and one ``httpx.AsyncClient``
per running event loop. Transport failures become ``Timeout`` or
``APIConnectionError``; a status of 400 or more becomes the exception the
provider module maps it to (``error_for``), else the generic mapping here.
"""

from __future__ import annotations

import json
import weakref
from dataclasses import dataclass, field

import httpx

from . import exceptions
from ._version import __version__

# litellm's chat default when the caller passes no timeout: a 600 s read and
# write deadline with a 5 s connect handshake (litellm/constants.py,
# COMPLETION_HTTP_FALLBACK_SECONDS and HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS).
DEFAULT_TIMEOUT = httpx.Timeout(600.0, connect=5.0)
USER_AGENT = f"literllm/{__version__}"


@dataclass
class Request:
    method: str
    url: str
    headers: dict = field(default_factory=dict)
    json: object = None
    content: bytes | None = None
    files: dict | None = None
    data: dict | None = None
    params: dict | None = None


_client: httpx.Client | None = None
_async_clients: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(headers={"user-agent": USER_AGENT}, timeout=DEFAULT_TIMEOUT)
    return _client


def async_client() -> httpx.AsyncClient:
    import asyncio

    loop = asyncio.get_running_loop()
    c = _async_clients.get(loop)
    if c is None:
        c = httpx.AsyncClient(headers={"user-agent": USER_AGENT}, timeout=DEFAULT_TIMEOUT)
        _async_clients[loop] = c
    return c


def _timeout(timeout):
    if timeout is None:
        return DEFAULT_TIMEOUT
    if isinstance(timeout, httpx.Timeout):
        return timeout
    return httpx.Timeout(float(timeout))


def _build(c, req: Request, timeout):
    return c.build_request(
        req.method,
        req.url,
        headers=req.headers,
        json=req.json,
        content=req.content,
        files=req.files,
        data=req.data,
        params=req.params,
        timeout=_timeout(timeout),
    )


def _transport_error(exc: Exception, provider: str, model: str) -> exceptions.APIError:
    if isinstance(exc, httpx.TimeoutException):
        # litellm's wording (exception_mapping_utils, APITimeoutError branch).
        reason = str(exc) or type(exc).__name__
        return exceptions.Timeout(
            message=f"APITimeoutError - Request timed out. Error_str: {reason}", llm_provider=provider, model=model
        )
    return exceptions.APIConnectionError(message=str(exc) or type(exc).__name__, llm_provider=provider, model=model)


def send(req: Request, *, provider: str, model: str, timeout=None, error_for=None) -> httpx.Response:
    c = client()
    try:
        resp = c.send(_build(c, req, timeout))
    except httpx.TransportError as e:
        raise _transport_error(e, provider, model) from e
    if resp.status_code >= 400:
        raise _status_error(resp, provider, model, error_for)
    return resp


async def asend(req: Request, *, provider: str, model: str, timeout=None, error_for=None) -> httpx.Response:
    c = async_client()
    try:
        resp = await c.send(_build(c, req, timeout))
    except httpx.TransportError as e:
        raise _transport_error(e, provider, model) from e
    if resp.status_code >= 400:
        raise _status_error(resp, provider, model, error_for)
    return resp


def open_stream(req: Request, *, provider: str, model: str, timeout=None, error_for=None) -> httpx.Response:
    """Send a streaming request now (so status errors raise at call time) and
    return the open response; ``lines`` reads it."""
    c = client()
    try:
        resp = c.send(_build(c, req, timeout), stream=True)
    except httpx.TransportError as e:
        raise _transport_error(e, provider, model) from e
    if resp.status_code >= 400:
        try:
            resp.read()
        finally:
            resp.close()
        raise _status_error(resp, provider, model, error_for)
    return resp


async def aopen_stream(req: Request, *, provider: str, model: str, timeout=None, error_for=None) -> httpx.Response:
    c = async_client()
    try:
        resp = await c.send(_build(c, req, timeout), stream=True)
    except httpx.TransportError as e:
        raise _transport_error(e, provider, model) from e
    if resp.status_code >= 400:
        try:
            await resp.aread()
        finally:
            await resp.aclose()
        raise _status_error(resp, provider, model, error_for)
    return resp


class _LineSplitter:
    """Splits decoded text on ``\\r\\n``, ``\\r`` and ``\\n`` only, as SSE
    framing does. httpx's ``iter_lines`` uses ``str.splitlines``, which also
    breaks on U+2028/U+2029 and so cuts provider text that contains them."""

    def __init__(self):
        self._buf = ""

    def feed(self, text: str) -> list:
        self._buf += text
        out = []
        while True:
            i = min((p for p in (self._buf.find("\r"), self._buf.find("\n")) if p != -1), default=-1)
            if i == -1:
                return out
            if self._buf[i] == "\r":
                if i + 1 == len(self._buf):
                    return out  # a \n may follow in the next piece
                end = i + 2 if self._buf[i + 1] == "\n" else i + 1
            else:
                end = i + 1
            out.append(self._buf[:i])
            self._buf = self._buf[end:]

    def flush(self) -> list:
        rest, self._buf = self._buf, ""
        if rest.endswith("\r"):
            rest = rest[:-1]
        return [rest] if rest else []


def lines(resp: httpx.Response, *, provider: str, model: str):
    split = _LineSplitter()
    try:
        for text in resp.iter_text():
            yield from split.feed(text)
        yield from split.flush()
    except httpx.TransportError as e:
        raise _transport_error(e, provider, model) from e
    finally:
        resp.close()


async def alines(resp: httpx.Response, *, provider: str, model: str):
    split = _LineSplitter()
    try:
        async for text in resp.aiter_text():
            for line in split.feed(text):
                yield line
        for line in split.flush():
            yield line
    except httpx.TransportError as e:
        raise _transport_error(e, provider, model) from e
    finally:
        await resp.aclose()


STATUS_CLASSES = {
    400: exceptions.BadRequestError,
    401: exceptions.AuthenticationError,
    402: exceptions.PaymentRequiredError,
    403: exceptions.PermissionDeniedError,
    404: exceptions.NotFoundError,
    408: exceptions.Timeout,
    # litellm's status fallback maps a 422 to BadRequestError carrying the 422.
    422: exceptions.BadRequestError,
    429: exceptions.RateLimitError,
    500: exceptions.InternalServerError,
    502: exceptions.BadGatewayError,
    503: exceptions.ServiceUnavailableError,
}


def error_message(text: str) -> str:
    """The provider's error message from an error body: ``error.message`` when
    the body is JSON shaped that way, else the body itself."""
    try:
        body = json.loads(text)
    except ValueError:
        return text
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(err, str):
            return err
        if isinstance(body.get("message"), str):
            return body["message"]
    return text


def _status_error(resp: httpx.Response, provider, model, error_for):
    status, text = resp.status_code, resp.text
    exc = error_for(status, text, resp.headers, model) if error_for is not None else None
    if exc is None:
        exc = generic_error(status, text, provider, model)
    if exc.response is None:
        exc.response = reply_without_credentials(exc.status_code or status, resp)
    if getattr(exc, "request", None) is None:
        exc.request = exc.response.request if exc.response is not None else None
    if not hasattr(exc, "provider_status_code"):
        exc.provider_status_code = status
    if getattr(exc, "litellm_response_headers", None) is None:
        exc.litellm_response_headers = resp.headers
    return exc


def reply_without_credentials(status: int, resp: httpx.Response) -> httpx.Response:
    """litellm's ``error_response_without_credentials``: the provider's body and
    headers under the mapped status, beside a request that keeps only the method
    and the URL without userinfo or query."""
    url = resp.request.url.copy_with(userinfo=b"", query=None, fragment=None)
    reply = httpx.Response(status_code=status, headers=resp.headers, request=httpx.Request(resp.request.method, url))
    # Already decoded: set the bytes directly so a content-encoding header is not applied twice.
    reply._content = resp.content
    return reply


def generic_error(status: int, text: str, provider: str, model: str) -> exceptions.APIError:
    cls = STATUS_CLASSES.get(status)
    message = error_message(text)
    if cls is None:
        return exceptions.APIError(message=message, llm_provider=provider, model=model, status_code=status)
    return cls(message=message, llm_provider=provider, model=model, status_code=status)
