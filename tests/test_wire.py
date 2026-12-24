import httpx


def test_records_json_request_and_sticky_reply(wire):
    wire.reply(status=201, json={"ok": True})
    for _ in range(2):
        r = httpx.post(wire.url + "/v1/x?a=1&a=2&b=", json={"k": "v"}, headers={"X-Api-Key": "k"})
        assert r.status_code == 201
        assert r.json() == {"ok": True}
    assert len(wire.requests) == 2
    rec = wire.requests[0]
    assert (rec.method, rec.path) == ("POST", "/v1/x")
    assert rec.query == {"a": ["1", "2"], "b": [""]}
    assert rec.headers["x-api-key"] == "k"
    assert rec.json() == {"k": "v"}


def test_multipart_ignores_boundary(wire):
    for _ in range(2):
        httpx.post(wire.url + "/up", data={"model": "whisper-1"}, files={"file": ("a.ogg", b"OggS", "audio/ogg")})
    a, b = wire.requests
    assert a.headers["content-type"] != b.headers["content-type"]
    assert a.multipart() == b.multipart() == {"model": "whisper-1", "file": ("a.ogg", "audio/ogg", b"OggS")}


def test_sse_reply(wire):
    wire.reply(sse=['{"a":1}', "[DONE]"])
    r = httpx.get(wire.url + "/s")
    assert r.headers["content-type"] == "text/event-stream"
    assert r.text == 'data: {"a":1}\n\ndata: [DONE]\n\n'


def test_clear(wire):
    httpx.get(wire.url)
    wire.clear()
    assert wire.requests == []
