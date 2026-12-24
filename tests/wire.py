"""A local recording HTTP server that both litellm and literllm talk to.

Tests point a client's ``api_base`` at ``Wire.url``, set the reply with
``Wire.reply(...)``, and read back what was sent from ``Wire.requests``. This
replaces mocks and monkeypatching: the client under test runs its real HTTP
path end to end. Standard library only.
"""

from __future__ import annotations

import email.parser
import email.policy
import json as _json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


@dataclass
class Recorded:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes

    def json(self):
        return _json.loads(self.body)

    def multipart(self) -> dict:
        """Parse a multipart/form-data body into ``{field: str | (filename, content_type, bytes)}``.

        Boundaries are dropped, so two bodies with the same fields compare equal.
        """
        ctype = self.headers.get("content-type", "")
        raw = b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + self.body
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(raw)
        out = {}
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_param("filename", header="content-disposition")
            payload = part.get_payload(decode=True) or b""
            if filename is None:
                out[name] = payload.decode("utf-8")
            else:
                out[name] = (filename, part.get_content_type(), payload)
        return out


@dataclass
class _Reply:
    status: int = 200
    headers: dict = field(default_factory=dict)
    body: bytes = b"{}"
    delay_s: float = 0.0


class Wire:
    def __init__(self):
        self.requests: list[Recorded] = []
        self._reply = _Reply(headers={"content-type": "application/json"})
        self._lock = threading.Lock()
        wire = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _handle(self):
                split = urlsplit(self.path)
                length = self.headers.get("content-length")
                if length is not None:
                    body = self.rfile.read(int(length))
                elif self.headers.get("transfer-encoding", "").lower() == "chunked":
                    body = self._read_chunked()
                else:
                    body = b""
                rec = Recorded(
                    method=self.command,
                    path=split.path,
                    query=parse_qs(split.query, keep_blank_values=True),
                    headers={k.lower(): v for k, v in self.headers.items()},
                    body=body,
                )
                with wire._lock:
                    wire.requests.append(rec)
                    reply = wire._reply
                if reply.delay_s:
                    time.sleep(reply.delay_s)
                try:
                    self.send_response(reply.status)
                    for k, v in reply.headers.items():
                        self.send_header(k, v)
                    self.send_header("content-length", str(len(reply.body)))
                    self.end_headers()
                    self.wfile.write(reply.body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _read_chunked(self) -> bytes:
                out = b""
                while True:
                    size = int(self.rfile.readline().strip().split(b";")[0], 16)
                    if size == 0:
                        self.rfile.readline()
                        return out
                    out += self.rfile.read(size)
                    self.rfile.readline()

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _handle

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def reply(self, status=200, headers=None, json=None, body=None, sse=None, delay_s=0.0):
        """Set the reply for every following request, until the next call."""
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        if sse is not None:
            data = "".join(f"data: {s}\n\n" for s in sse).encode("utf-8")
            hdrs.setdefault("content-type", "text/event-stream")
        elif json is not None:
            data = _json.dumps(json).encode("utf-8")
            hdrs.setdefault("content-type", "application/json")
        elif body is not None:
            data = body if isinstance(body, bytes) else body.encode("utf-8")
        else:
            data = b""
        with self._lock:
            self._reply = _Reply(status=status, headers=hdrs, body=data, delay_s=delay_s)

    def clear(self):
        with self._lock:
            self.requests.clear()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
