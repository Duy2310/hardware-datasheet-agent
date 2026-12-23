"""The preflight check, against a fake Ollama server (no network, no model)."""

from __future__ import annotations

import json

import pytest
from fake_ollama import FakeOllama

from datasheet_agent import preflight
from datasheet_agent.preflight import check, main, report_lines, warnings_for

REF = {"datasheet": "ne555.pdf", "datasheet_bytes": 100, "ollama_version": "0.40.25",
       "model_digest": "a80c4f17acd5"}


@pytest.fixture
def fake():
    f = FakeOllama(models=["llama3.2:latest"])
    yield f
    f.close()


@pytest.fixture
def setup(tmp_path, fake):
    pdf = tmp_path / "ne555.pdf"
    pdf.write_bytes(b"x" * 100)
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(REF), encoding="utf-8")
    return pdf, ref


def test_matching_setup_has_no_warnings(setup, fake):
    pdf, ref = setup
    pre = check(pdf, "llama3.2", fake.url, ref)
    assert pre["ollama_version"] == "0.40.25" and pre["datasheet_bytes"] == 100
    assert pre["model_digest"] == fake.digest and pre["commit"]
    assert [w for w in pre["warnings"] if "tracked" not in w] == []
    assert "OK" in report_lines({**pre, "warnings": []})[-1]


def test_each_difference_warns_but_nothing_raises(setup, fake):
    pdf, ref = setup
    fake.version, fake.digest = "0.40.24", "ffff" * 16
    pdf.write_bytes(b"x" * 99)
    text = " ".join(check(pdf, "llama3.2", fake.url, ref)["warnings"])
    assert "0.40.24" in text and "ffffffffffff" in text and "99 bytes" in text


def test_missing_pdf_and_unreachable_ollama_are_reported(setup):
    pdf, ref = setup
    pdf.unlink()
    pre = check(pdf, "llama3.2", "http://127.0.0.1:9", ref)
    assert pre["ollama_version"] == "unknown" and pre["datasheet_bytes"] is None
    assert len(pre["warnings"]) >= 3


def test_other_datasheet_is_not_compared_by_size(setup, fake):
    facts = {"tracked_changes": [], "ollama_version": "0.40.25", "model": "m",
             "model_digest": "a80c4f17acd5xx", "datasheet": "kt.pdf", "datasheet_bytes": 5}
    assert warnings_for(facts, REF) == []


def test_missing_reference_warns(setup, fake, tmp_path):
    pdf, _ = setup
    pre = check(pdf, "llama3.2", fake.url, tmp_path / "nope.json")
    assert any("reference" in w for w in pre["warnings"])


def test_tracked_changes_ignore_results(monkeypatch):
    out = " M src/a.py\n M evals/results/x.json"

    def fake_git(*args):
        return "main" if "--abbrev-ref" in args else ("abc" if args[0] == "rev-parse" else out)

    monkeypatch.setattr(preflight, "_git", fake_git)
    facts = preflight.git_facts()
    assert facts["tracked_changes"] == [" M src/a.py"]


def test_main_prints_and_exits_zero(setup, fake, capsys):
    pdf, ref = setup
    assert main(["--pdf", str(pdf), "--ollama-url", fake.url, "--reference", str(ref)]) == 0
    assert "Ollama:   0.40.25" in capsys.readouterr().out
