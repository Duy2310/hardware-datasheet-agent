"""Slow or stalled Ollama answers: deadlines, token limit, progress, saved partial runs.

From a real run: the evaluation sat on one question with no output until Ctrl-C,
which lost every finished answer. The fake server here stalls on purpose.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fake_ollama import FakeOllama

from datasheet_agent.demo import write_pdf
from datasheet_agent.evaluate import main, rescore, run
from datasheet_agent.library import load_datasheet
from datasheet_agent.local import OllamaChat, OllamaError, OllamaTimeout

DATA = Path(__file__).parent / "data"
PAGES = [
    "KT7210 Precision Timers\nFeatures\nOutput can sink or source 150 mA",
    "Revision history",
    (DATA / "kt7210_page3.txt").read_text(encoding="utf-8"),
    (DATA / "kt7210_page4.txt").read_text(encoding="utf-8"),
]
QUESTIONS = [
    {"id": "pin-reset-d", "kind": "pin", "page": 3, "pin": "RESET", "expect_pin": "4",
     "other_package_pins": ["10"], "question": "On the KT7210C in the D (SOIC) package, which pin number is RESET?"},
    {"id": "pin-reset-fn", "kind": "pin", "page": 3, "pin": "RESET", "expect_pin": "10",
     "other_package_pins": ["4"], "question": "On the KT7210M in the FN (LCC) package, which pin number is RESET?"},
    {"id": "pin-out-d", "kind": "pin", "page": 3, "pin": "OUT", "expect_pin": "3",
     "other_package_pins": ["7"], "question": "On the KT7210C in the D (SOIC) package, which pin number is OUT?"},
]
REPLIES = {"D (SOIC) package, which pin number is RESET": "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]",
           "FN (LCC)": "Datasheet facts:\n- RESET is pin 10 [kt7210.pdf p.3]",
           "OUT?": "Datasheet facts:\n- OUT is pin 3 [kt7210.pdf p.3]"}


def reply(body):
    question = body["messages"][-1]["content"].rsplit("Question:", 1)[1]
    return next(text for key, text in REPLIES.items() if key in question)


@pytest.fixture
def fake():
    f = FakeOllama(models=["llama3.2:latest"], reply=reply)
    yield f
    f.close()


@pytest.fixture
def sheet(tmp_path):
    return load_datasheet(write_pdf(PAGES, tmp_path / "kt7210.pdf"))


@pytest.fixture
def qpath(tmp_path, sheet):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"name": "kt7210", "datasheet": str(sheet.path), "questions": QUESTIONS}),
                    encoding="utf-8")
    return path


def chat_for(fake, sheet, **kw):
    chat = OllamaChat(model="llama3.2", base_url=fake.url, **kw)
    chat.add_datasheet(sheet)
    return chat


# --- the chat itself ----------------------------------------------------------------


def test_deadline_holds_while_a_read_is_blocked(fake, sheet):
    fake.stall_after = 3  # three words, then the socket read blocks
    chat = chat_for(fake, sheet, idle_timeout=30, deadline=1)
    t0 = time.monotonic()
    with pytest.raises(OllamaTimeout) as e:
        chat.ask(QUESTIONS[0]["question"])
    assert time.monotonic() - t0 < 5
    assert e.value.kind == "deadline" and e.value.partial == "Datasheet facts:\n- RESET "


def test_cut_off_stream_is_an_error_not_an_answer(fake, sheet):
    fake.cut_after = 3  # Ollama died after three words, no "done" chunk
    chat = chat_for(fake, sheet)
    with pytest.raises(OllamaError, match="before the answer was complete"):
        chat.ask(QUESTIONS[0]["question"])


def test_non_json_line_is_an_ollama_error(fake, sheet):
    fake.garbage_after = 2  # e.g. a proxy answering with an HTML error page
    chat = chat_for(fake, sheet)
    with pytest.raises(OllamaError, match="isn't valid JSON"):
        chat.ask(QUESTIONS[0]["question"])


def test_idle_timeout_when_nothing_arrives(fake, sheet):
    fake.stall_after = 0  # like a model that never starts answering
    chat = chat_for(fake, sheet, idle_timeout=0.5, deadline=30)
    with pytest.raises(OllamaTimeout) as e:
        chat.ask(QUESTIONS[0]["question"])
    assert e.value.kind == "idle" and e.value.partial == ""


def test_deadline_stops_an_answer_that_keeps_streaming(fake, sheet):
    # Tokens keep coming, so the idle timeout never fires; the deadline does,
    # and the client hangs up so Ollama stops generating.
    fake.reply = " ".join(["again"] * 200)
    fake.word_delay = 0.05
    chat = chat_for(fake, sheet, idle_timeout=30, deadline=1)
    with pytest.raises(OllamaTimeout) as e:
        chat.ask("Which pin is RESET?")
    assert e.value.kind == "deadline" and 0 < e.value.partial.count("again") < 200
    for _ in range(40):
        if fake.disconnects:
            break
        time.sleep(0.05)
    assert fake.disconnects == 1


def test_run_records_a_cut_off_answer_as_error_not_accuracy(fake, qpath, sheet, tmp_path):
    def cut_second(body):
        fake.cut_after = 3 if "FN (LCC)" in body["messages"][-1]["content"].rsplit("Question:", 1)[1] else None
        return reply(body)

    fake.reply = cut_second
    _, path = run(qpath, sheet.path, "llama3.2", fake.url, tmp_path / "out", echo=lambda s: None)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [q["outcome"] for q in saved["questions"]] == ["completed", "error", "completed"]
    assert "before the answer was complete" in saved["questions"][1]["error"]
    assert saved["summary"]["correct_value"] == {"passed": 2, "of": 2, "unverified": 0}


def test_output_is_bounded_and_progress_is_reported(fake, sheet):
    fake.word_delay = 0.05
    chat = chat_for(fake, sheet, num_predict=256)
    chat.progress_every = 0.1
    seen = []
    chat.progress = lambda elapsed, chars, first: seen.append((elapsed, chars, first))
    answer = chat.ask(QUESTIONS[0]["question"])
    assert fake.requests[0]["options"]["num_predict"] == 256
    assert seen and seen[-1][1] > 0 and seen[-1][2] is not None
    assert answer.stats["output_tokens"] == 8 and answer.stats["seconds_to_first_token"] is not None


# --- the evaluation ----------------------------------------------------------------


def test_run_saves_every_question_and_keeps_timeouts_out_of_accuracy(fake, qpath, sheet, tmp_path):
    def slow_second(body):
        fake.stall_after = 2 if "FN (LCC)" in body["messages"][-1]["content"].rsplit("Question:", 1)[1] else None
        return reply(body)

    fake.reply = slow_second
    result, path = run(qpath, sheet.path, "llama3.2", fake.url, tmp_path / "out",
                       echo=lambda s: None, idle_timeout=30, deadline=1)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["run"]["status"] == "complete"
    assert [q["outcome"] for q in saved["questions"]] == ["completed", "timeout_deadline", "completed"]
    assert saved["outcomes"] == {"completed": 2, "timeout_deadline": 1}
    assert saved["summary"]["correct_value"] == {"passed": 2, "of": 2, "unverified": 0}  # the timeout isn't a wrong answer
    timed_out = saved["questions"][1]
    assert timed_out["scores"]["correct_value"] is None and timed_out["model_answer"].startswith("Datasheet")
    assert saved["settings"]["deadline_seconds"] == 1 and saved["settings"]["num_predict"] == 1024


def test_truncated_answer_is_recorded_not_scored(fake, qpath, sheet, tmp_path):
    fake.done_reason = "length"
    result, _ = run(qpath, sheet.path, "llama3.2", fake.url, tmp_path / "out", echo=lambda s: None,
                    only=["1"])
    assert result["questions"][0]["outcome"] == "truncated"
    assert result["summary"]["correct_value"] == {"passed": 0, "of": 0, "unverified": 0}


def test_interrupted_run_keeps_finished_answers(fake, qpath, sheet, tmp_path, monkeypatch, capsys):
    real_ask = OllamaChat.ask
    calls = []

    def ask(self, question, on_text=lambda s: None, on_cite=lambda s: None):
        calls.append(question)
        if len(calls) == 2:
            on_text("Datasheet facts:\n- RESET")
            raise KeyboardInterrupt
        return real_ask(self, question, on_text, on_cite)

    monkeypatch.setattr(OllamaChat, "ask", ask)
    code = main(["--model", "llama3.2", "--questions", str(qpath), "--ollama-url", fake.url,
                 "--out", str(tmp_path / "out")])
    assert code == 130 and "saved in" in capsys.readouterr().out
    path = next((tmp_path / "out").glob("*.json"))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["run"]["status"] == "interrupted"
    assert [q["outcome"] for q in saved["questions"]] == ["completed", "interrupted"]
    assert saved["questions"][1]["model_answer"] == "Datasheet facts:\n- RESET"
    assert saved["summary"]["correct_value"] == {"passed": 1, "of": 1, "unverified": 0}
    # Rescoring leaves unfinished answers unscored.
    again, _ = rescore(path, qpath, out_dir=tmp_path / "rescored")
    assert again["questions"][1]["scores"]["correct_value"] is None
    assert again["outcomes"] == {"completed": 1, "interrupted": 1}


def test_only_one_question_by_number_or_id(fake, qpath, sheet, tmp_path, capsys):
    for key in ("2", "pin-reset-fn"):
        assert main(["--model", "llama3.2", "--questions", str(qpath), "--ollama-url", fake.url,
                     "--out", str(tmp_path / key), "--only", key]) == 0
        saved = json.loads(next((tmp_path / key).glob("*only-pin-reset-fn.json")).read_text(encoding="utf-8"))
        assert [q["id"] for q in saved["questions"]] == ["pin-reset-fn"]
        assert saved["settings"]["questions_selected"] == ["pin-reset-fn"]
    assert main(["--model", "llama3.2", "--questions", str(qpath), "--ollama-url", fake.url,
                 "--out", str(tmp_path), "--only", "99"]) == 1
