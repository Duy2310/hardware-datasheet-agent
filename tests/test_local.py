from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from datasheet_agent import cli
from datasheet_agent.library import DatasheetError, load_datasheet
from datasheet_agent.local import MockChat, OllamaChat, OllamaError, normalize_url, parse_citations

# --- mock backend ----------------------------------------------------------


def test_mock_answers_with_passages(demo_pdf):
    chat = MockChat()
    chat.add_datasheet(load_datasheet(demo_pdf))
    streamed = []
    a = chat.ask("my output oscillates with a ceramic capacitor", on_text=streamed.append)
    assert a.text.startswith("[Mock mode")
    assert "ESR" in a.text
    assert a.sources[0].label() == "dm1117.pdf, p. 3"
    assert streamed == [a.text]


def test_mock_needs_a_datasheet():
    with pytest.raises(DatasheetError, match="Load at least one"):
        MockChat().ask("hi")


def test_rejects_pdf_without_text(tmp_path, make_pdf):
    blank = make_pdf("scan.pdf", [" "])
    with pytest.raises(DatasheetError, match="no text layer"):
        MockChat().add_datasheet(load_datasheet(blank))


def test_rejects_duplicates(demo_pdf):
    chat = MockChat()
    chat.add_datasheet(load_datasheet(demo_pdf))
    with pytest.raises(DatasheetError, match="already loaded"):
        chat.add_datasheet(load_datasheet(demo_pdf))


# --- citations -------------------------------------------------------------


def test_parse_citations():
    text = (
        "Max is 15 V [dm1117.pdf p.2]. Dropout [DM1117.PDF, pp. 2-3]; see [page 3] "
        "and [other.pdf p.9] and [notes]."
    )
    assert parse_citations(text, ["dm1117.pdf"]) == [
        ("dm1117.pdf", 2, 2),
        ("dm1117.pdf", 2, 3),
        ("dm1117.pdf", 3, 3),
    ]
    # With two datasheets, a bare [page 3] is ambiguous and skipped.
    assert parse_citations("[p.3]", ["a.pdf", "b.pdf"]) == []


def test_normalize_url():
    assert normalize_url("127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert normalize_url("http://0.0.0.0:11434/") == "http://localhost:11434"


# --- ollama backend against a fake Ollama server ----------------------------


class FakeOllama:
    """Speaks enough of Ollama's HTTP API: GET /api/tags, POST /api/chat (streamed)."""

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
                if body["model"] not in fake.models:
                    self._send(404, json.dumps({"error": f"model '{body['model']}' not found"}).encode())
                    return
                words = fake.reply.split(" ")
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


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.close()


def test_ollama_answer_streams_and_cites(ollama, demo_pdf):
    chat = OllamaChat(base_url=ollama.url)
    assert chat.choose_model() is None
    chat.add_datasheet(load_datasheet(demo_pdf))

    streamed = []
    a = chat.ask("absolute maximum input voltage?", on_text=streamed.append)
    assert a.text == "Max VIN is 15 V [dm1117.pdf p.2]."
    assert "".join(streamed) == a.text
    assert [s.label() for s in a.sources] == ["dm1117.pdf, p. 2"]
    assert any(s.start_page == 2 for s in a.pages_searched)

    req = ollama.requests[0]
    assert req["model"] == "llama3.1:8b" and req["stream"] is True
    assert req["options"]["num_ctx"] == 8192
    assert req["messages"][0]["role"] == "system"
    assert "[dm1117.pdf p.2]" in req["messages"][-1]["content"]
    assert req["messages"][-1]["content"].endswith("Question: absolute maximum input voltage?")


def test_ollama_keeps_history_and_drops_made_up_pages(ollama, demo_pdf):
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(load_datasheet(demo_pdf))
    chat.ask("absolute maximum input voltage?")
    ollama.reply = "See [dm1117.pdf p.40] for details."
    a = chat.ask("and the minimum?")
    assert a.sources == []  # page 40 was never shown to the model
    msgs = ollama.requests[1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "absolute maximum input voltage?"


def test_ollama_switches_to_an_installed_model(demo_pdf):
    fake = FakeOllama(models=["qwen2.5:7b"])
    try:
        chat = OllamaChat(model="llama3.1:8b", base_url=fake.url)
        assert "using qwen2.5:7b" in chat.choose_model()
        chat.add_datasheet(load_datasheet(demo_pdf))
        chat.ask("tab pin?")
        assert fake.requests[0]["model"] == "qwen2.5:7b"
    finally:
        fake.close()


def test_ollama_missing_model_error(ollama, demo_pdf):
    chat = OllamaChat(model="nope:1b", base_url=ollama.url)
    chat.add_datasheet(load_datasheet(demo_pdf))
    with pytest.raises(OllamaError, match="ollama pull nope:1b"):
        chat.ask("hi")


def test_ollama_with_no_models():
    fake = FakeOllama(models=[])
    try:
        with pytest.raises(OllamaError, match="ollama pull"):
            OllamaChat(base_url=fake.url).choose_model()
    finally:
        fake.close()


def test_ollama_not_running():
    with pytest.raises(OllamaError, match="Can't reach Ollama"):
        OllamaChat(base_url="http://127.0.0.1:9").choose_model()


# --- backend choice in the CLI ---------------------------------------------


def test_auto_falls_back_to_mock(capsys):
    chat = cli.make_chat("auto", None, None, "http://127.0.0.1:9")
    assert isinstance(chat, MockChat)
    assert "mock mode" in capsys.readouterr().out


def test_auto_uses_ollama_when_running(ollama):
    chat = cli.make_chat("auto", None, None, ollama.url)
    assert isinstance(chat, OllamaChat)


def test_explicit_ollama_fails_loudly():
    with pytest.raises(OllamaError):
        cli.make_chat("ollama", None, None, "http://127.0.0.1:9")


def test_cli_one_question_in_mock_mode(demo_pdf, capsys):
    assert cli.main(["-b", "mock", str(demo_pdf), "-q", "dropout voltage at 800 mA"]) == 0
    out = capsys.readouterr().out
    assert "1.30 V max" in out
