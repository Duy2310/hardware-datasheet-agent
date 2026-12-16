from __future__ import annotations

import base64
from types import SimpleNamespace as NS

import pytest

from datasheet_agent import library
from datasheet_agent.library import DatasheetError, expand_paths, load_datasheet
from datasheet_agent.session import DatasheetChat, SourceIndex

PDF = b"%PDF-1.4\n%fake\n"


@pytest.fixture
def pdf(tmp_path):
    def make(name="ne555.pdf", data=PDF):
        p = tmp_path / name
        p.write_bytes(data)
        return p

    return make


# --- library ---------------------------------------------------------------


def test_document_block(pdf):
    sheet = load_datasheet(pdf())
    block = sheet.to_document_block()
    assert block["type"] == "document"
    assert block["title"] == "ne555.pdf"
    assert block["citations"] == {"enabled": True}
    assert base64.b64decode(block["source"]["data"]) == PDF
    assert "\n" not in block["source"]["data"]


@pytest.mark.parametrize(
    "name,data,msg",
    [("a.txt", PDF, "Not a PDF"), ("a.pdf", b"hello", "does not look like a PDF")],
)
def test_rejects_non_pdfs(pdf, name, data, msg):
    with pytest.raises(DatasheetError, match=msg):
        load_datasheet(pdf(name, data))


def test_missing_file(tmp_path):
    with pytest.raises(DatasheetError, match="No such file"):
        load_datasheet(tmp_path / "nope.pdf")


def test_size_limit(pdf, monkeypatch):
    monkeypatch.setattr(library, "MAX_TOTAL_PDF_BYTES", 10)
    with pytest.raises(DatasheetError, match="limit"):
        load_datasheet(pdf())


def test_expand_paths(pdf, tmp_path, monkeypatch):
    a, b = pdf("a.pdf"), pdf("b.PDF")
    pdf("notes.txt")
    assert expand_paths([str(tmp_path)]) == [a, b]
    monkeypatch.chdir(tmp_path)
    assert [p.name for p in expand_paths(["*.pdf", "a.pdf"])] == ["a.pdf"]


# --- citations -------------------------------------------------------------


def cite(title, start, end, idx=0):
    return NS(type="page_location", document_title=title, document_index=idx,
              start_page_number=start, end_page_number=end)


def test_source_index_numbers_and_dedupes():
    idx = SourceIndex()
    s1 = idx.add(cite("ne555.pdf", 5, 6))
    s2 = idx.add(cite("ne555.pdf", 9, 12))
    assert idx.add(cite("ne555.pdf", 5, 6)) is s1
    assert (s1.number, s1.label()) == (1, "ne555.pdf, p. 5")
    assert (s2.number, s2.label()) == (2, "ne555.pdf, pp. 9-11")
    assert idx.add(NS(type="char_location")) is None


# --- chat with a fake client -----------------------------------------------


class FakeStream:
    def __init__(self, events, final):
        self.events, self.final = events, final

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        yield from self.events

    def get_final_message(self):
        return self.final


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kwargs):
        # Copy messages: the chat keeps appending to the same list.
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def reply(text, citations=(), stop="end_turn", model="claude-opus-5-5"):
    events = [NS(type="citation", citation=c) for c in citations]
    events += [NS(type="text", text=text), NS(type="content_block_stop")]
    content = [NS(type="thinking", thinking=""), NS(type="text", text=text)]
    final = NS(content=content, stop_reason=stop, model=model, stop_details=None)
    return FakeStream(events, final)


def test_ask_streams_cites_and_keeps_history(pdf):
    client = FakeClient([
        reply("Max supply is 16 V.", [cite("ne555.pdf", 4, 5)]),
        reply("Pin 4 is RESET."),
    ])
    chat = DatasheetChat(client)
    chat.add_datasheet(load_datasheet(pdf()))

    texts, cites = [], []
    a = chat.ask("Max VCC?", on_text=texts.append, on_cite=cites.append)
    assert a.text == "Max supply is 16 V."
    assert [s.label() for s in a.sources] == ["ne555.pdf, p. 4"]
    assert texts == ["Max supply is 16 V."] and len(cites) == 1

    first = client.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "high"}
    assert [b["type"] for b in first["messages"][0]["content"]] == ["document", "text"]

    chat.ask("Which pin is reset?")
    second = client.calls[1]["messages"]
    # The datasheet is sent once; later turns carry only the question.
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[2]["content"] == [{"type": "text", "text": "Which pin is reset?"}]
    # The full assistant content, thinking block included, goes back.
    assert second[1]["content"][0].type == "thinking"


def test_failed_request_requeues_datasheet(pdf):
    client = FakeClient([RuntimeError("network down"), reply("ok")])
    chat = DatasheetChat(client)
    chat.add_datasheet(load_datasheet(pdf()))
    with pytest.raises(RuntimeError):
        chat.ask("hi")
    assert chat.messages == []
    chat.ask("hi again")
    assert client.calls[1]["messages"][0]["content"][0]["type"] == "document"


def test_needs_a_datasheet():
    with pytest.raises(DatasheetError, match="Load at least one"):
        DatasheetChat(FakeClient([])).ask("hi")


def test_rejects_duplicate_and_oversize(pdf, monkeypatch):
    chat = DatasheetChat(FakeClient([]))
    chat.add_datasheet(load_datasheet(pdf("a.pdf")))
    with pytest.raises(DatasheetError, match="already loaded"):
        chat.add_datasheet(load_datasheet(pdf("a.pdf")))
    from datasheet_agent import session
    monkeypatch.setattr(session, "MAX_TOTAL_PDF_BYTES", len(PDF) + 1)
    with pytest.raises(DatasheetError, match="over the"):
        chat.add_datasheet(load_datasheet(pdf("b.pdf")))


def test_reports_fallback_model(pdf):
    chat = DatasheetChat(FakeClient([reply("x", model="claude-opus-5")]))
    chat.add_datasheet(load_datasheet(pdf()))
    assert chat.ask("q").served_by == "claude-opus-5"
