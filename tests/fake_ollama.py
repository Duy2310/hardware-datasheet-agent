"""A fake Ollama server for tests: speaks enough of its HTTP API, no model needed."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeOllama:
    """Speaks enough of Ollama's HTTP API: GET /api/tags, POST /api/chat (streamed).

    `reply` is the answer text, or a function from the request body to the text.
    """

    def __init__(self, models=("llama3.1:8b",), reply="Max VIN is 15 V [dm1117.pdf p.2]."):
        self.models = list(models)
        self.reply = reply
        self.requests: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, payload: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/api/tags":
                    body = {"models": [{"name": m} for m in fake.models]}
                    self._send(200, json.dumps(body).encode())
                else:
                    self._send(404, b"{}")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                name = body["model"] if ":" in body["model"] else body["model"] + ":latest"
                if body["model"] not in fake.models and name not in fake.models:  # like Ollama
                    self._send(404, json.dumps({"error": f"model '{body['model']}' not found"}).encode())
                    return
                reply = fake.reply(body) if callable(fake.reply) else fake.reply
                words = reply.split(" ")
                lines = [
                    {"message": {"role": "assistant", "content": w + (" " if i < len(words) - 1 else "")}, "done": False}
                    for i, w in enumerate(words)
                ]
                lines.append({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"})
                self._send(200, b"".join(json.dumps(x).encode() + b"\n" for x in lines), "application/x-ndjson")

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
