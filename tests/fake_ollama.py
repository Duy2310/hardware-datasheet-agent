"""A fake Ollama server for tests: speaks enough of its HTTP API, no model needed."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    """Speaks enough of Ollama's HTTP API: GET /api/tags, POST /api/chat (streamed).

    `reply` is the answer text, or a function from the request body to the text.
    To test slow answers: `word_delay` waits between streamed words; `stall_after`
    sends that many words and then sends nothing (the client's read blocks) until
    close(); `done_reason` is what the last chunk says ("stop" or "length").
    """

    def __init__(self, models=("llama3.1:8b",), reply="Max VIN is 15 V [dm1117.pdf p.2]."):
        self.models = list(models)
        self.reply = reply
        self.version = "0.40.25"
        self.digest = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
        self.word_delay = 0.0
        self.stall_after: int | None = None
        self.done_reason = "stop"
        self.cut_after: int | None = None  # send that many words, then close without "done"
        self.garbage_after: int | None = None  # send that many words, then a non-JSON line
        self.requests: list[dict] = []
        self.disconnects = 0  # streams the client closed before the end
        self._closing = threading.Event()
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
                if self.path == "/api/version":
                    self._send(200, json.dumps({"version": fake.version}).encode())
                elif self.path == "/api/tags":
                    body = {"models": [{"name": m, "digest": fake.digest} for m in fake.models]}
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
                lines.append({"message": {"role": "assistant", "content": ""}, "done": True,
                              "done_reason": fake.done_reason, "prompt_eval_count": 1200, "eval_count": len(words)})
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                try:
                    for i, line in enumerate(lines):
                        if fake.cut_after is not None and i >= fake.cut_after:
                            return
                        if fake.garbage_after is not None and i >= fake.garbage_after:
                            self.wfile.write(b"<html>502 Bad Gateway</html>\n")
                            self.wfile.flush()
                            return
                        if fake.stall_after is not None and i >= fake.stall_after:
                            fake._closing.wait(30)  # a stalled stream: nothing more is sent
                            return
                        self.wfile.write(json.dumps(line).encode() + b"\n")
                        self.wfile.flush()
                        if fake.word_delay:
                            time.sleep(fake.word_delay)
                except OSError:
                    fake.disconnects += 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self._closing.set()
        self.server.shutdown()
        self.server.server_close()
