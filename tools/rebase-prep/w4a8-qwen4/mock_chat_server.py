#!/usr/bin/env python3
"""A minimal OpenAI-compatible streaming chat server, for validating aiperf
invocations before spending a GPU session on them.

It answers POST /v1/chat/completions with an SSE stream of `max_completion_tokens`
(or `max_tokens`) single-token chunks and a final usage block, and records every
request body it saw to a JSONL file so the request shape (messages, temperature,
min_tokens, stream_options) can be inspected afterwards.

Not a model: the token content is synthetic and the timings are a fixed sleep.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = os.environ.get("MOCK_LOG", "/results/mock-requests.jsonl")
DELAY = float(os.environ.get("MOCK_TOKEN_DELAY_S", "0.002"))
_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args) -> None:  # silence the default access log
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path.rstrip("/").endswith("/health"):
            self._json(200, {"status": "ok"})
        elif "/models" in self.path:
            self._json(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            self._json(400, {"error": "bad json"})
            return
        with _lock, open(LOG, "a") as fh:
            fh.write(json.dumps(body) + "\n")
        if "completions" not in self.path:
            self._json(404, {"error": "not found"})
            return

        want = body.get("max_completion_tokens") or body.get("max_tokens") or 8
        want = int(want)
        usage_in = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
        model = body.get("model", "mock")
        rid = f"cmpl-{time.time_ns()}"
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()

        def emit(payload: dict) -> None:
            data = f"data: {json.dumps(payload)}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        chunk = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()),
                 "model": model}
        emit({**chunk, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                    "finish_reason": None}]})
        for i in range(want):
            time.sleep(DELAY)
            emit({**chunk, "choices": [{"index": 0, "delta": {"content": f"tok{i} "},
                                        "finish_reason": None}]})
        emit({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
              "usage": {"prompt_tokens": usage_in, "completion_tokens": want,
                        "total_tokens": usage_in + want}})
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
