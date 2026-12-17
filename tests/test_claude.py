"""The optional Claude backend, tested with a fake client (no API key, no cost)."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from datasheet_agent.claude_backend import ClaudeChat
from datasheet_agent.library import DatasheetError, load_datasheet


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


def cite(title, start, end):
    return NS(type="page_location", document_title=title, document_index=0,
              start_page_number=start, end_page_number=end)


def reply(text, citations=(), stop="end_turn", model="claude-opus-5-5"):
    events = [NS(type="citation", citation=c) for c in citations]
    events += [NS(type="text", text=text), NS(type="content_block_stop")]
    content = [NS(type="thinking", thinking=""), NS(type="text", text=text)]
    final = NS(content=content, stop_reason=stop, model=model, stop_details=None)
    return FakeStream(events, final)


@pytest.fixture
def sheet(make_pdf):
    return load_datasheet(make_pdf("ne555.pdf", ["VCC 4.5 V to 16 V"]))


def test_ask_streams_cites_and_keeps_history(sheet):
    client = FakeClient([
        reply("Max supply is 16 V.", [cite("ne555.pdf", 4, 5), cite("ne555.pdf", 9, 12)]),
        reply("Pin 4 is RESET."),
    ])
    chat = ClaudeChat(client)
    chat.add_datasheet(sheet)

    texts, cites = [], []
    a = chat.ask("Max VCC?", on_text=texts.append, on_cite=cites.append)
    assert a.text == "Max supply is 16 V."
    # end_page_number from the API is exclusive.
    assert [s.label() for s in a.sources] == ["ne555.pdf, p. 4", "ne555.pdf, pp. 9-11"]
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


def test_failed_request_requeues_datasheet(sheet):
    client = FakeClient([RuntimeError("network down"), reply("ok")])
    chat = ClaudeChat(client)
    chat.add_datasheet(sheet)
    with pytest.raises(RuntimeError):
        chat.ask("hi")
    assert chat.messages == []
    chat.ask("hi again")
    assert client.calls[1]["messages"][0]["content"][0]["type"] == "document"


def test_size_limit(sheet, make_pdf, monkeypatch):
    monkeypatch.setattr(ClaudeChat, "max_total_bytes", sheet.size + 1)
    chat = ClaudeChat(FakeClient([]))
    chat.add_datasheet(sheet)
    with pytest.raises(DatasheetError, match="over the"):
        chat.add_datasheet(load_datasheet(make_pdf("b.pdf")))


def test_reports_fallback_model(sheet):
    chat = ClaudeChat(FakeClient([reply("x", model="claude-opus-5")]))
    chat.add_datasheet(sheet)
    assert chat.ask("q").served_by == "claude-opus-5"


def test_rejects_unknown_effort():
    with pytest.raises(ValueError):
        ClaudeChat(FakeClient([]), effort="huge")

