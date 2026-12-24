import asyncio
import socket

import pytest

from literllm import _http, exceptions


def _req(wire, path="/x"):
    return _http.Request("POST", wire.url + path, json={"a": 1})


def test_send_sets_user_agent_and_returns(wire):
    wire.reply(json={"ok": 1})
    resp = _http.send(_req(wire), provider="openai", model="m")
    assert resp.json() == {"ok": 1}
    assert wire.requests[0].headers["user-agent"].startswith("literllm/")


@pytest.mark.parametrize(
    "status,cls",
    [
        (400, exceptions.BadRequestError),
        (401, exceptions.AuthenticationError),
        (403, exceptions.PermissionDeniedError),
        (404, exceptions.NotFoundError),
        (408, exceptions.Timeout),
        (422, exceptions.BadRequestError),
        (429, exceptions.RateLimitError),
        (500, exceptions.InternalServerError),
        (502, exceptions.BadGatewayError),
        (503, exceptions.ServiceUnavailableError),
        (418, exceptions.APIError),
    ],
)
def test_status_mapping_sends_once(wire, status, cls):
    wire.reply(status=status, json={"error": {"message": "nope"}})
    with pytest.raises(cls) as ei:
        _http.send(_req(wire), provider="openai", model="m")
    assert type(ei.value) is cls
    assert ei.value.status_code == status
    assert ei.value.llm_provider == "openai"
    assert ei.value.model == "m"
    assert "nope" in str(ei.value)
    assert len(wire.requests) == 1


def test_timeout_and_connection_error(wire):
    wire.reply(json={}, delay_s=1.0)
    with pytest.raises(exceptions.Timeout):
        _http.send(_req(wire), provider="openai", model="m", timeout=0.2)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(exceptions.APIConnectionError):
        _http.send(_http.Request("POST", f"http://127.0.0.1:{port}/x"), provider="openai", model="m")


def test_async_client_per_loop(wire):
    wire.reply(json={"ok": 2})

    async def go():
        resp = await _http.asend(_req(wire), provider="openai", model="m")
        return resp.json(), _http.async_client()

    (a, ca), (b, cb) = asyncio.run(go()), asyncio.run(go())
    assert a == b == {"ok": 2}
    assert ca is not cb


def test_stream_status_error_raises_on_open(wire):
    wire.reply(status=429, json={"error": {"message": "slow"}})
    with pytest.raises(exceptions.RateLimitError):
        _http.open_stream(_req(wire), provider="openai", model="m")
    wire.reply(sse=["1", "2"])
    resp = _http.open_stream(_req(wire), provider="openai", model="m")
    assert [ln for ln in _http.lines(resp, provider="openai", model="m") if ln] == ["data: 1", "data: 2"]
