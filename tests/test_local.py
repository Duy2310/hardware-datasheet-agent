from __future__ import annotations

import pytest

from datasheet_agent import cli
from datasheet_agent.library import DatasheetError, load_datasheet
from datasheet_agent.local import MockChat, OllamaChat, OllamaError, normalize_url, parse_citations
from fake_ollama import FakeOllama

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


def test_ollama_does_not_switch_to_another_installed_model():
    fake = FakeOllama(models=["qwen2.5:7b", "phi3:mini"])
    try:
        chat = OllamaChat(model="llama3.1:8b", base_url=fake.url)
        with pytest.raises(OllamaError) as e:
            chat.choose_model()
        msg = str(e.value)
        assert "llama3.1:8b" in msg and "qwen2.5:7b, phi3:mini" in msg and "ollama pull llama3.1:8b" in msg
        assert chat.model == "llama3.1:8b"  # unchanged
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


def test_ollama_asks_again_when_the_answer_pastes_the_excerpts(make_pdf):
    """Only once, with a note after the question; the first answer is kept."""
    pdf = make_pdf("dm1117.pdf", ["DM1117 regulator", "Max VIN is 15 V\nDropout 1.1 V"])
    pasted = "Datasheet facts:\n" + "\n".join(f"Row {i} of the table" for i in range(8))
    good = "Datasheet facts:\n- Max VIN is 15 V [dm1117.pdf p.2]\nNot verified:\n- Nothing"
    fake = FakeOllama(reply=lambda body: good if OllamaChat.RETRY_NOTE in body["messages"][-1]["content"]
                      else pasted)
    try:
        chat = OllamaChat(base_url=fake.url)
        chat.add_datasheet(load_datasheet(pdf))
        streamed = []
        a = chat.ask("What is the max VIN?", on_text=streamed.append)
    finally:
        fake.close()
    assert len(fake.requests) == 2
    assert a.text == good and not a.warnings
    assert a.first_attempt["text"] == pasted and len(a.first_attempt["warnings"]) == 8
    assert OllamaChat.RETRY_MESSAGE in "".join(streamed)
    assert chat.turns[-1] == ("What is the max VIN?", good)


def test_ollama_asks_only_once_more(make_pdf):
    pdf = make_pdf("dm1117.pdf", ["DM1117 regulator", "Max VIN is 15 V"])
    pasted = "Datasheet facts:\n" + "\n".join(f"Row {i} of the table" for i in range(8))
    fake = FakeOllama(reply=pasted)
    try:
        chat = OllamaChat(base_url=fake.url)
        chat.add_datasheet(load_datasheet(pdf))
        a = chat.ask("What is the max VIN?")
    finally:
        fake.close()
    assert len(fake.requests) == 2 and a.text == pasted and a.warnings and a.first_attempt


def test_excerpts_lose_whole_number_section_numbers_only():
    from datasheet_agent.local import without_section_numbers
    text = ("4 Pin Configuration and Functions\n1\n3 2 1 20 19\nRESET 4 10 Input Active low\n"
            "6.3 Recommended Operating Conditions\n5 Specifications\nNE555 0 70\n18 V")
    # Subsection numbers stay: without '5.1', table titles read like rows and got
    # copied into the facts (io-absmax, io-recommended in 2026-12-20_235510).
    assert without_section_numbers(text) == (
        "Pin Configuration and Functions\n1\n3 2 1 20 19\nRESET 4 10 Input Active low\n"
        "6.3 Recommended Operating Conditions\nSpecifications\nNE555 0 70\n18 V")
    assert without_section_numbers("(5.1 Absolute Maximum Ratings)\nIO Output current") == \
        "(5.1 Absolute Maximum Ratings)\nIO Output current"
    assert without_section_numbers("(4 Pin Configuration and Functions)\nNC 1, 3") == \
        "(Pin Configuration and Functions)\nNC 1, 3"


def test_the_model_sees_no_section_number_before_the_pin_table(make_pdf):
    # pin-reset-d: '4 Pin Configuration and Functions' led llama3.2 to paste page 3.
    from pathlib import Path
    page3 = (Path(__file__).parent / "data" / "kt7210_page3.txt").read_text(encoding="utf-8")
    chat = OllamaChat(base_url="http://127.0.0.1:9")
    chat.add_datasheet(load_datasheet(make_pdf("kt7210.pdf", ["KT7210", "x", page3])))
    q = "On the KT7210C in the D (SOIC) package, which pin number is RESET?"
    prompt = chat.build_messages(q, chat.find_passages(q))[-1]["content"]
    assert "Pin Configuration and Functions" in prompt
    assert "4 Pin Configuration" not in prompt


def _server(status: int, body: bytes):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_something_else_on_the_port_gets_its_own_message():
    srv = _server(200, b"<html>hello</html>")
    try:
        with pytest.raises(OllamaError, match="answered, but not like Ollama"):
            OllamaChat(base_url=f"http://127.0.0.1:{srv.server_port}").installed_models()
    finally:
        srv.shutdown()


def test_http_error_gets_its_own_message():
    srv = _server(404, b"nope")
    try:
        with pytest.raises(OllamaError, match="answered HTTP 404"):
            OllamaChat(base_url=f"http://127.0.0.1:{srv.server_port}").installed_models()
    finally:
        srv.shutdown()
