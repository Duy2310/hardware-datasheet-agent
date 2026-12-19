"""NE555 pin numbers and voltage limits, checked by code.

tests/data/ne555_page3.txt and ne555_page4.txt are the text pypdf extracts from
pages 3 (Pin Configuration and Functions) and 4 (Specifications) of TI's NE555
datasheet, SLFS022K. In page 3 the pin table for the 8-pin and the 20-pin FK
packages is flattened, which once made a local model answer that RESET is pin 3,
and later pin 18; RESET is pin 4. In page 4 the recommended supply range is split
over three lines ('NA555, NE555, SA555 4.5 16' / 'V'), which the model couldn't
read.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fake_ollama import FakeOllama

from datasheet_agent.demo import write_pdf
from datasheet_agent.library import load_datasheet
from datasheet_agent.local import MockChat, OllamaChat
from datasheet_agent.search import passages_of
from datasheet_agent.verify import (
    check_answer,
    find_pin_tables,
    parse_pin_table,
    parse_ratings,
    pin_facts,
    rating_facts,
)

DATA = Path(__file__).parent / "data"
PAGE3 = (DATA / "ne555_page3.txt").read_text(encoding="utf-8")
PAGE4 = (DATA / "ne555_page4.txt").read_text(encoding="utf-8")

# 8-pin packages (D, P, PS, PW, JG), then the 20-pin FK package.
NE555_PINS = {
    "GND": ("1", "2"),
    "TRIG": ("2", "5"),
    "OUT": ("3", "7"),
    "RESET": ("4", "10"),
    "CONT": ("5", "12"),
    "THRES": ("6", "15"),
    "DISCH": ("7", "17"),
    "VCC": ("8", "20"),
}


@pytest.fixture
def ne555(tmp_path):
    """A 4-page PDF whose pages 3 and 4 are the real extracted NE555 pages."""
    pages = [
        "NE555 Precision Timers\nFeatures\nOutput can sink or source 200 mA",
        "Revision history",
        PAGE3,
        PAGE4,
    ]
    return load_datasheet(write_pdf(pages, tmp_path / "ne555.pdf"))


@pytest.fixture
def tables(ne555):
    return find_pin_tables([ne555])


# --- reading the pin table -----------------------------------------------------


def test_reads_every_ne555_pin():
    table = parse_pin_table(PAGE3, "ne555.pdf", 3)
    assert {r.name: r.numbers for r in table.rows} == NE555_PINS
    assert table.columns == ["D (SOIC), P (PDIP), PS (SO), PW (TSSOP), JG (CDIP)", "FK (LCCC)"]
    assert table.get("NC") is None  # no-connect pins are not a pin to answer with


def test_reset_is_pin_4_not_3_or_18():
    row = parse_pin_table(PAGE3).get("RESET")
    assert row.numbers[0] == "4"
    assert 3 not in row.all_numbers and 18 not in row.all_numbers
    assert parse_pin_table(PAGE3).get("OUT").numbers[0] == "3"


def test_survives_the_pdf_round_trip(ne555, tables):
    assert [(t.document, t.page) for t in tables] == [("ne555.pdf", 3)]
    assert tables[0].get("RESET").numbers == ("4", "10")


def test_pages_without_a_pin_table():
    assert parse_pin_table("Electrical Characteristics\nVCC 4.5 V 16 V") is None
    assert parse_pin_table("Pin functions\nonly prose here") is None


def test_pin_facts_for_the_question(tables):
    facts = pin_facts("Which pin is RESET, and what if it floats?", tables)
    assert "RESET: pin 4 (D (SOIC)" in facts and "pin 10 (FK (LCCC) package)" in facts
    assert "[ne555.pdf p.3]" in facts
    assert "OUT:" not in facts
    assert facts.count("\n") >= 1
    every_pin = pin_facts("Show me the pinout", tables)
    assert all(f"{name}: pin {nums[0]}" in every_pin for name, nums in NE555_PINS.items())
    assert pin_facts("What is the maximum supply voltage?", tables) == ""


# --- checking answers: pin numbers ----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "According to [ne555.pdf p.3], the pin labeled as RESET is pin 18.",
        "RESET is pin 3 [ne555.pdf p.3].",
        "The reset pin is pin 3.",
        "Pin 3 (RESET) must be pulled high.",
        "OUT is pin 4.",
        "DISCH is pin 3, the output.",
    ],
)
def test_wrong_pin_numbers_are_flagged(answer, ne555, tables):
    result = check_answer(answer, [ne555], tables)
    assert len(result.warnings) == 1
    assert "pin table on ne555.pdf p.3" in result.warnings[0]


@pytest.mark.parametrize(
    "answer",
    [
        "RESET is pin 4 [ne555.pdf p.3].",
        "Connect pin 4 (RESET) to VCC when you don't use it.",
        "On the FK package RESET is pin 10.",
        "OUT is pin 3 and DISCH is pin 7.",
        "Pin 8 (VCC) is the supply; GND is pin 1.",
    ],
)
def test_right_pin_numbers_pass(answer, ne555, tables):
    result = check_answer(answer, [ne555], tables)
    assert result.warnings == []
    assert result.checks >= 1


# --- checking answers: voltage limits and quotes ---------------------------------


def test_supply_range_values_are_checked_against_the_cited_page(ne555, tables):
    ok = check_answer(
        "The supply range is 4.5 V to 16 V [ne555.pdf p.3]. The SE555 maximum is 18V [ne555.pdf p.3].",
        [ne555], tables,
    )
    assert ok.warnings == [] and ok.checks == 3

    wrong = check_answer("The NE555 runs from 4.5 V to 20 V [ne555.pdf p.3].", [ne555], tables)
    assert wrong.warnings == ["20 V is not on p.3, which the answer cites for it."]

    wrong_page = check_answer("The supply range is 4.5 V to 16 V [ne555.pdf p.1].", [ne555], tables)
    assert len(wrong_page.warnings) == 2  # right numbers, wrong page

    # Values without a citation are reasoning, not checked.
    assert check_answer("Likely your 12 V supply is fine.", [ne555], tables).checks == 0


def test_quotes_must_be_in_the_datasheet(ne555, tables):
    real = check_answer('It says "Active low reset input forces output and discharge low."', [ne555], tables)
    assert real.warnings == []
    made_up = check_answer(
        '"For a valid reset voltage condition, use an external pullup resistor" [ne555.pdf p.3]',
        [ne555], tables,
    )
    assert any("not in the datasheet text" in w for w in made_up.warnings)


# --- in the backends -----------------------------------------------------------


def test_mock_mode_shows_checked_pin_facts(ne555):
    chat = MockChat()
    chat.add_datasheet(ne555)
    answer = chat.ask("Which pin is RESET?")
    assert "Checked facts" in answer.text
    assert "RESET: pin 4" in answer.text


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.close()


def test_ollama_gets_checked_pin_facts_and_wrong_answers_are_flagged(ollama, ne555):
    ollama.reply = "Datasheet facts:\n- RESET is pin 18 [ne555.pdf p.3]"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(ne555)
    answer = chat.ask("Which pin is RESET, and what happens if I leave it floating?")

    request = ollama.requests[0]
    assert request["options"]["temperature"] == 0
    prompt = request["messages"][-1]["content"]
    assert prompt.startswith("CHECKED FACTS:")
    assert "RESET: pin 4" in prompt
    assert "Datasheet facts:" in request["messages"][0]["content"]  # the answer format

    assert len(answer.warnings) == 1 and "RESET is pin 18" in answer.warnings[0]


def test_ollama_correct_answer_passes(ollama, ne555):
    ollama.reply = (
        "Datasheet facts:\n- RESET is pin 4 on the D and P packages [ne555.pdf p.3]\n"
        "- VCC supply range is 4.5V to 16V [ne555.pdf p.3]\n"
        "Reasoning:\n- Likely a floating RESET picks up noise.\nNot verified:\n- Nothing"
    )
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(ne555)
    answer = chat.ask("Which pin is RESET?")
    assert answer.warnings == []
    assert answer.checks == 3
    assert [s.label() for s in answer.sources] == ["ne555.pdf, p. 3"]


# --- voltage limits: the ratings tables -----------------------------------------


def ratings_by(kind: str):
    return {(r.parameter, r.variant): (r.values, r.unit)
            for r in parse_ratings(PAGE4, "ne555.pdf", 4) if r.kind.startswith(kind)}


def test_reads_absolute_maximum_ratings():
    absmax = ratings_by("Absolute")
    assert absmax[("VCC Supply voltage", None)] == ({"MAX": "18"}, "V")
    assert absmax[("IO Output current", None)] == ({"MAX": "±225"}, "mA")
    assert absmax[("Tstg Storage temperature", None)] == ({"MIN": "-65", "MAX": "150"}, "°C")


def test_reads_recommended_supply_range_split_over_lines():
    rec = ratings_by("Recommended")
    assert rec[("VCC Supply voltage", "NA555, NE555, SA555")] == ({"MIN": "4.5", "MAX": "16"}, "V")
    assert rec[("VCC Supply voltage", "SE555")] == ({"MIN": "4.5", "MAX": "18"}, "V")
    assert rec[("IO Output current", None)] == ({"MAX": "±200"}, "mA")
    assert rec[("TA Operating free-air temperature", "NE555")] == ({"MIN": "0", "MAX": "70"}, "°C")


def test_page_footer_is_not_a_rating():
    assert len(parse_ratings(PAGE4)) == 14
    assert not any("2026" in r.describe() for r in parse_ratings(PAGE4))


def test_rating_facts_give_both_limits_for_maximum_questions():
    ratings = parse_ratings(PAGE4, "ne555.pdf", 4)
    facts = rating_facts("What is the maximum supply voltage?", ratings).splitlines()
    assert facts == [
        "Absolute maximum rating: VCC Supply voltage: max 18 V [ne555.pdf p.4]",
        "Recommended operating condition: VCC Supply voltage, NA555, NE555, SA555: min 4.5 V, max 16 V [ne555.pdf p.4]",
        "Recommended operating condition: VCC Supply voltage, SE555: min 4.5 V, max 18 V [ne555.pdf p.4]",
    ]
    current = rating_facts("What's the maximum output current?", ratings)
    assert "±225 mA" in current and "±200 mA" in current and "Supply" not in current
    assert rating_facts("Which pin is RESET?", ratings) == ""


def test_values_from_a_table_range_are_found(ne555, tables):
    result = check_answer(
        "Recommended supply: 4.5 V to 16 V [ne555.pdf p.4]. Absolute maximum: 18 V [ne555.pdf p.4].",
        [ne555], tables,
    )
    assert result.warnings == [] and result.checks == 3
    assert check_answer("Up to 20 V [ne555.pdf p.4].", [ne555], tables).warnings == [
        "20 V is not on p.4, which the answer cites for it."
    ]


def test_passages_keep_their_table_heading(ne555):
    page4 = [p.text for p in passages_of([ne555]) if p.page == 4]
    assert any(t.startswith("5.3 Recommended Operating Conditions") for t in page4)
    assert any(t.startswith("(5.1 Absolute Maximum Ratings)\n") for t in page4)


# --- the answer format ----------------------------------------------------------


def test_reasoning_and_uncited_lines_under_facts_are_flagged(ne555, tables):
    answer = """Datasheet facts:
RESET is pin 4 [ne555.pdf p.3]
Likely: If you leave pin 4 (RESET) floating, it will not cause a significant issue.
The reset input overrides all other inputs.
Reasoning:
- Likely noise resets the timer.
Not verified:
- Nothing"""
    warnings = check_answer(answer, [ne555], tables).warnings
    assert warnings == [
        'Reasoning was listed as a datasheet fact: "Likely: If you leave pin 4 (RESET) floating, it will not cause a si..."',
        'Listed as a datasheet fact but no page is cited: "The reset input overrides all other inputs."',
    ]


def test_well_formed_answer_has_no_format_warnings(ne555, tables):
    answer = """Datasheet facts:
- Absolute maximum supply voltage is 18 V [ne555.pdf p.4]
- Recommended NE555 supply is 4.5 V to 16 V [ne555.pdf p.4]
Reasoning:
- Likely a 12 V supply is a safe choice.
Not verified:
- Nothing"""
    assert check_answer(answer, [ne555], tables).warnings == []


def test_ollama_gets_checked_ratings(ollama, ne555):
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(ne555)
    ollama.reply = "Datasheet facts:\n- Recommended NE555 supply is 4.5 V to 16 V [ne555.pdf p.4]"
    answer = chat.ask("What is the maximum supply voltage?")
    prompt = ollama.requests[0]["messages"][-1]["content"]
    assert prompt.startswith("CHECKED FACTS:\nAbsolute maximum rating: VCC Supply voltage: max 18 V [ne555.pdf p.4]")
    assert "min 4.5 V, max 16 V [ne555.pdf p.4]" in prompt
    assert answer.warnings == []
    assert [s.label() for s in answer.sources] == ["ne555.pdf, p. 4"]


def test_mock_mode_shows_checked_ratings(ne555):
    chat = MockChat()
    chat.add_datasheet(ne555)
    text = chat.ask("What is the maximum supply voltage?").text
    assert "Checked facts" in text and "max 18 V" in text and "max 16 V" in text


# --- found on a real llama3.2 run ----------------------------------------------


def test_citation_with_extra_words_counts_as_cited(ne555, tables):
    # llama3.2 wrote this; it used to raise "no page is cited".
    answer = "Datasheet facts:\nRESET is pin 4 [ne555.pdf p.3]\nRESET is pin 10 [ne555.pdf p.3 (FK package)]"
    result = check_answer(answer, [ne555], tables)
    assert result.warnings == []
    assert result.checks == 2


def test_checked_facts_are_shown_even_when_the_model_leaves_them_out(ollama, ne555):
    # llama3.2 gave only the 18 V absolute maximum and skipped the recommended range.
    ollama.reply = "Datasheet facts:\nAbsolute maximum rating: VCC Supply voltage: max 18 V [ne555.pdf p.4]"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(ne555)
    answer = chat.ask("What is the maximum supply voltage?")
    assert "NA555, NE555, SA555: min 4.5 V, max 16 V [ne555.pdf p.4]" in answer.checked_facts
    assert answer.warnings == []

    other = chat.ask("What does the THRES pin do?")
    assert other.checked_facts.startswith("From the pin table on [ne555.pdf p.3]:\nTHRES: pin 6")
    assert "Supply voltage" not in other.checked_facts
