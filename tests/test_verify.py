"""Pin numbers and voltage limits, checked by code.

tests/data/kt7210_page3.txt and kt7210_page4.txt are made-up pages for a fictional
timer, the KT7210, written to come out of pypdf with the same jumbled layout as a
real 555 timer datasheet: the pin table for the 8-pin and 20-pin packages is
flattened and mixed with the list of no-connect pins (on a real NE555 this made a
local model answer that RESET is pin 3, and later pin 18; it is pin 4), and the
recommended supply range is split over three lines ('KT7210C, KT7210I 3 15' / 'V').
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
    copied_excerpts,
    find_pin_tables,
    parse_pin_table,
    parse_ratings,
    pin_facts,
    without_asked_pin_rows,
    rating_facts,
)

DATA = Path(__file__).parent / "data"
PAGE3 = (DATA / "kt7210_page3.txt").read_text(encoding="utf-8")
PAGE4 = (DATA / "kt7210_page4.txt").read_text(encoding="utf-8")

# 8-pin packages (D, P, DGK, JD), then the 20-pin FN package.
PINS = {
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
def kt7210(tmp_path):
    """A 4-page PDF whose pages 3 and 4 are the KT7210 test pages."""
    pages = [
        "KT7210 Precision Timers\nFeatures\nOutput can sink or source 150 mA",
        "Revision history",
        PAGE3,
        PAGE4,
    ]
    return load_datasheet(write_pdf(pages, tmp_path / "kt7210.pdf"))


@pytest.fixture
def tables(kt7210):
    return find_pin_tables([kt7210])


# --- reading the pin table -----------------------------------------------------


def test_reads_every_pin():
    table = parse_pin_table(PAGE3, "kt7210.pdf", 3)
    assert {r.name: r.numbers for r in table.rows} == PINS
    assert table.columns == ["D (SOIC), P (PDIP), DGK (VSSOP), JD (CERDIP)", "FN (LCC)"]
    assert table.get("NC") is None  # no-connect pins are not a pin to answer with


def test_reset_is_pin_4_not_3_or_18():
    row = parse_pin_table(PAGE3).get("RESET")
    assert row.numbers[0] == "4"
    assert 3 not in row.all_numbers and 18 not in row.all_numbers
    assert parse_pin_table(PAGE3).get("OUT").numbers[0] == "3"


def test_survives_the_pdf_round_trip(kt7210, tables):
    assert [(t.document, t.page) for t in tables] == [("kt7210.pdf", 3)]
    assert tables[0].get("RESET").numbers == ("4", "10")


def test_pages_without_a_pin_table():
    assert parse_pin_table("Electrical Characteristics\nVCC 4.5 V 16 V") is None
    assert parse_pin_table("Pin functions\nonly prose here") is None


def test_pin_facts_for_the_question(tables):
    facts = pin_facts("Which pin is RESET, and what if it floats?", tables)
    assert "RESET: pin 4 (D (SOIC)" in facts and "pin 10 (FN (LCC) package)" in facts
    assert "[kt7210.pdf p.3]" in facts
    assert "OUT:" not in facts
    assert facts.count("\n") >= 1
    every_pin = pin_facts("Show me the pinout", tables)
    assert all(f"{name}: pin {nums[0]}" in every_pin for name, nums in PINS.items())
    assert pin_facts("What is the maximum supply voltage?", tables) == ""


# --- checking answers: pin numbers ----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "According to [kt7210.pdf p.3], the pin labeled as RESET is pin 18.",
        "RESET is pin 3 [kt7210.pdf p.3].",
        "The reset pin is pin 3.",
        "Pin 3 (RESET) must be pulled high.",
        "OUT is pin 4.",
        "DISCH is pin 3, the output.",
    ],
)
def test_wrong_pin_numbers_are_flagged(answer, kt7210, tables):
    result = check_answer(answer, [kt7210], tables)
    assert len(result.warnings) == 1
    assert "pin table on kt7210.pdf p.3" in result.warnings[0]


@pytest.mark.parametrize(
    "answer",
    [
        "RESET is pin 4 [kt7210.pdf p.3].",
        "Connect pin 4 (RESET) to VCC when you don't use it.",
        "On the FN package RESET is pin 10.",
        "OUT is pin 3 and DISCH is pin 7.",
        "Pin 8 (VCC) is the supply; GND is pin 1.",
    ],
)
def test_right_pin_numbers_pass(answer, kt7210, tables):
    result = check_answer(answer, [kt7210], tables)
    assert result.warnings == []
    assert result.checks >= 1


# --- checking answers: voltage limits and quotes ---------------------------------


def test_supply_range_values_are_checked_against_the_cited_page(kt7210, tables):
    ok = check_answer(
        "The supply range is 3 V to 15 V [kt7210.pdf p.3]. The KT7210M maximum is 18V [kt7210.pdf p.3].",
        [kt7210], tables,
    )
    assert ok.warnings == [] and ok.checks == 3

    wrong = check_answer("The KT7210C runs from 3 V to 20 V [kt7210.pdf p.3].", [kt7210], tables)
    assert wrong.warnings == ["20 V is not on p.3, which the answer cites for it."]

    wrong_page = check_answer("The supply range is 3 V to 15 V [kt7210.pdf p.1].", [kt7210], tables)
    assert len(wrong_page.warnings) == 2  # right numbers, wrong page

    # Values without a citation are reasoning, not checked.
    assert check_answer("Likely your 12 V supply is fine.", [kt7210], tables).checks == 0


def test_quotes_must_be_in_the_datasheet(kt7210, tables):
    real = check_answer('It says "Pulling this pin low stops the timer and turns the output and discharge switch off."', [kt7210], tables)
    assert real.warnings == []
    made_up = check_answer(
        '"For a valid reset voltage condition, use an external pullup resistor" [kt7210.pdf p.3]',
        [kt7210], tables,
    )
    assert any("not in the datasheet text" in w for w in made_up.warnings)


def test_reasoning_numbers_not_in_datasheet_are_notes_not_warnings(kt7210, tables):
    # 15 V is on page 4 of the KT7210; 77 mA is nowhere. Neither is a warning.
    ok = check_answer("Datasheet facts:\nNothing\nReasoning:\n- Likely the supply must stay under 15 V.\n", [kt7210], tables)
    assert ok.warnings == [] and ok.notes == []
    advice = check_answer("Datasheet facts:\nNothing\nReasoning:\n- Likely a 12 V supply and 77 mA load, 77 mA again.\n", [kt7210], tables)
    assert advice.warnings == []
    assert advice.notes.count("77 mA (in the reasoning)") == 1  # listed once
    # Numbers under "Datasheet facts" are not notes; the cited-value check handles them.
    facts = check_answer("Datasheet facts:\n- It draws 77 mA.\nReasoning:\n- Likely fine.\n", [kt7210], tables)
    assert facts.notes == []


# --- in the backends -----------------------------------------------------------


def test_mock_mode_shows_checked_pin_facts(kt7210):
    chat = MockChat()
    chat.add_datasheet(kt7210)
    answer = chat.ask("Which pin is RESET?")
    assert "Checked facts" in answer.text
    assert "RESET: pin 4" in answer.text


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.close()


def test_ollama_gets_checked_pin_facts_and_wrong_answers_are_flagged(ollama, kt7210):
    ollama.reply = "Datasheet facts:\n- RESET is pin 18 [kt7210.pdf p.3]"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    answer = chat.ask("Which pin is RESET, and what happens if I leave it floating?")

    request = ollama.requests[0]
    assert request["options"]["temperature"] == 0
    prompt = request["messages"][-1]["content"]
    assert prompt.startswith("CHECKED FACTS:")
    assert "RESET: pin 4" in prompt
    assert "Datasheet facts:" in request["messages"][0]["content"]  # the answer format

    assert len(answer.warnings) == 1 and "RESET is pin 18" in answer.warnings[0]


def test_ollama_correct_answer_passes(ollama, kt7210):
    ollama.reply = (
        "Datasheet facts:\n- RESET is pin 4 on the D and P packages [kt7210.pdf p.3]\n"
        "- VCC supply range is 3V to 15V [kt7210.pdf p.3]\n"
        "Reasoning:\n- Likely a floating RESET picks up noise.\nNot verified:\n- Nothing"
    )
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    answer = chat.ask("Which pin is RESET?")
    assert answer.warnings == []
    assert answer.checks == 3
    assert [s.label() for s in answer.sources] == ["kt7210.pdf, p. 3"]


# --- voltage limits: the ratings tables -----------------------------------------


def ratings_by(kind: str):
    return {(r.parameter, r.variant): (r.values, r.unit)
            for r in parse_ratings(PAGE4, "kt7210.pdf", 4) if r.kind.startswith(kind)}


def test_reads_absolute_maximum_ratings():
    absmax = ratings_by("Absolute")
    assert absmax[("VCC Supply voltage", None)] == ({"MAX": "20"}, "V")
    assert absmax[("IO Output current", None)] == ({"MAX": "±250"}, "mA")
    assert absmax[("Tstg Storage temperature", None)] == ({"MIN": "-60", "MAX": "150"}, "°C")


def test_reads_recommended_supply_range_split_over_lines():
    rec = ratings_by("Recommended")
    assert rec[("VCC Supply voltage", "KT7210C, KT7210I")] == ({"MIN": "3", "MAX": "15"}, "V")
    assert rec[("VCC Supply voltage", "KT7210M")] == ({"MIN": "3", "MAX": "18"}, "V")
    assert rec[("IO Output current", None)] == ({"MAX": "±150"}, "mA")
    assert rec[("TA Operating ambient temperature", "KT7210C")] == ({"MIN": "0", "MAX": "70"}, "°C")


def test_page_footer_is_not_a_rating():
    assert len(parse_ratings(PAGE4)) == 13
    assert not any("2026" in r.describe() for r in parse_ratings(PAGE4))


def test_rating_facts_give_both_limits_for_maximum_questions():
    ratings = parse_ratings(PAGE4, "kt7210.pdf", 4)
    facts = rating_facts("What is the maximum supply voltage?", ratings).splitlines()
    assert facts == [
        "Absolute maximum rating: VCC Supply voltage: max 20 V [kt7210.pdf p.4]",
        "Recommended operating condition: VCC Supply voltage, KT7210C, KT7210I: min 3 V, max 15 V [kt7210.pdf p.4]",
        "Recommended operating condition: VCC Supply voltage, KT7210M: min 3 V, max 18 V [kt7210.pdf p.4]",
    ]
    current = rating_facts("What's the maximum output current?", ratings)
    assert "±250 mA" in current and "±150 mA" in current and "Supply" not in current
    assert rating_facts("Which pin is RESET?", ratings) == ""


def test_rating_facts_keep_only_the_named_parts_rows():
    # ta-range: with every part's TA row, llama3.2 rewrote the asked one as
    # "MIN 0 °C" / "MAX 70 °C" and cited only the second line.
    ratings = parse_ratings(PAGE4, "kt7210.pdf", 4)
    facts = rating_facts("What is the maximum supply voltage of the KT7210M?", ratings).splitlines()
    assert facts == [
        "Absolute maximum rating: VCC Supply voltage: max 20 V [kt7210.pdf p.4]",
        "Recommended operating condition: VCC Supply voltage, KT7210M: min 3 V, max 18 V [kt7210.pdf p.4]",
    ]
    facts = rating_facts("What is the maximum supply voltage of the KT7210I?", ratings)
    assert "KT7210C, KT7210I: min 3 V, max 15 V" in facts and "KT7210M" not in facts
    # No part named, or a part with no row of its own: every row stays.
    assert len(rating_facts("What is the maximum supply voltage of the KT7210?", ratings).splitlines()) == 3


def test_values_from_a_table_range_are_found(kt7210, tables):
    result = check_answer(
        "Recommended supply: 3 V to 15 V [kt7210.pdf p.4]. Absolute maximum: 20 V [kt7210.pdf p.4].",
        [kt7210], tables,
    )
    assert result.warnings == [] and result.checks == 3
    assert check_answer("Up to 24 V [kt7210.pdf p.4].", [kt7210], tables).warnings == [
        "24 V is not on p.4, which the answer cites for it."
    ]


def test_passages_keep_their_table_heading(kt7210):
    page4 = [p.text for p in passages_of([kt7210]) if p.page == 4]
    assert any(t.startswith("5.3 Recommended Operating Conditions") for t in page4)
    assert any(t.startswith("(5.1 Absolute Maximum Ratings)\n") for t in page4)


# --- the answer format ----------------------------------------------------------


def test_reasoning_and_uncited_lines_under_facts_are_flagged(kt7210, tables):
    answer = """Datasheet facts:
RESET is pin 4 [kt7210.pdf p.3]
Likely: If you leave pin 4 (RESET) floating, it will not cause a significant issue.
The reset input overrides all other inputs.
Reasoning:
- Likely noise resets the timer.
Not verified:
- Nothing"""
    warnings = check_answer(answer, [kt7210], tables).warnings
    assert warnings == [
        'Reasoning was listed as a datasheet fact: "Likely: If you leave pin 4 (RESET) floating, it will not cause a si..."',
        'Listed as a datasheet fact but no page is cited: "The reset input overrides all other inputs."',
    ]


def test_well_formed_answer_has_no_format_warnings(kt7210, tables):
    answer = """Datasheet facts:
- Absolute maximum supply voltage is 20 V [kt7210.pdf p.4]
- Recommended KT7210C supply is 3 V to 15 V [kt7210.pdf p.4]
Reasoning:
- Likely a 12 V supply is a safe choice.
Not verified:
- Nothing"""
    assert check_answer(answer, [kt7210], tables).warnings == []


def test_ollama_gets_checked_ratings(ollama, kt7210):
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    ollama.reply = "Datasheet facts:\n- Recommended KT7210C supply is 3 V to 15 V [kt7210.pdf p.4]"
    answer = chat.ask("What is the maximum supply voltage?")
    prompt = ollama.requests[0]["messages"][-1]["content"]
    assert prompt.startswith("CHECKED FACTS:\nAbsolute maximum rating: VCC Supply voltage: max 20 V [kt7210.pdf p.4]")
    assert "min 3 V, max 15 V [kt7210.pdf p.4]" in prompt
    assert answer.warnings == []
    assert [s.label() for s in answer.sources] == ["kt7210.pdf, p. 4"]


def test_mock_mode_shows_checked_ratings(kt7210):
    chat = MockChat()
    chat.add_datasheet(kt7210)
    text = chat.ask("What is the maximum supply voltage?").text
    assert "Checked facts" in text and "max 20 V" in text and "max 15 V" in text


# --- found on real llama3.2 runs with the NE555 datasheet -------------------


def test_citation_with_extra_words_counts_as_cited(kt7210, tables):
    # llama3.2 wrote this; it used to raise "no page is cited".
    answer = "Datasheet facts:\nRESET is pin 4 [kt7210.pdf p.3]\nRESET is pin 10 [kt7210.pdf p.3 (FN package)]"
    result = check_answer(answer, [kt7210], tables)
    assert result.warnings == []
    assert result.checks == 2


def test_checked_facts_are_shown_even_when_the_model_leaves_them_out(ollama, kt7210):
    # llama3.2 gave only the absolute maximum and skipped the recommended range.
    ollama.reply = "Datasheet facts:\nAbsolute maximum rating: VCC Supply voltage: max 20 V [kt7210.pdf p.4]"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    answer = chat.ask("What is the maximum supply voltage?")
    assert "KT7210C, KT7210I: min 3 V, max 15 V [kt7210.pdf p.4]" in answer.checked_facts
    assert answer.warnings == []

    other = chat.ask("What does the THRES pin do?")
    assert other.checked_facts.startswith("From the pin table on [kt7210.pdf p.3]:\nTHRES: pin 6")
    assert "Supply voltage" not in other.checked_facts


# --- found in the first llama3.2 evaluation (evals/results/2026-12-19_015559...) ------


def test_value_from_a_row_that_shares_the_unit_line(kt7210, tables):
    # In the ambient temperature table the '°C' line follows only the first row
    # (KT7210C), so the page text never puts '85' next to a unit. The NE555 page
    # has the same layout, and "70 °C" there was wrongly flagged.
    ratings = parse_ratings(PAGE4, "kt7210.pdf", 4)
    ok = check_answer("KT7210I ambient temperature: -40 °C to 85 °C [kt7210.pdf p.4]",
                      [kt7210], tables, ratings)
    assert ok.warnings == [] and ok.checks == 2
    # Still caught: a value in no row, the right number with the wrong unit, a wrong page.
    for wrong in ("KT7210I maximum is 90 °C [kt7210.pdf p.4]",
                  "KT7210I maximum is 85 V [kt7210.pdf p.4]",
                  "KT7210I maximum is 85 °C [kt7210.pdf p.3]"):
        assert len(check_answer(wrong, [kt7210], tables, ratings).warnings) == 1, wrong


def test_ollama_answer_with_a_shared_unit_value_passes(ollama, kt7210):
    ollama.reply = "Datasheet facts:\n- KT7210M ambient temperature max 125 °C [kt7210.pdf p.4]"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    answer = chat.ask("What is the operating temperature range of the KT7210M?")
    assert answer.warnings == [] and answer.checks == 1


# --- package asked about (evals: Q5 answered RESET = pin 12 for the FK package) ----------


def test_pin_facts_lead_with_the_package_asked_about(tables):
    fn = pin_facts("On the KT7210M in the FN (LCC) package, which pin number is RESET?", tables)
    assert fn.splitlines()[1].startswith("RESET is pin 10 on the FN (LCC) package. ")
    # The other packages' numbers are not offered: llama3.2 copied "pin 4" from them.
    assert "pin 4" not in fn
    d = pin_facts("On the KT7210C in the D (SOIC) package, which pin is RESET?", tables)
    # Only the package named, not the whole column (llama3.2 copied the list, Q4 on c8096a3).
    assert d.splitlines()[1].startswith("RESET is pin 4 on the D (SOIC) package. ")
    assert "PDIP" not in d and "pin 10" not in d
    two = pin_facts("Which pin is RESET on the P (PDIP) and FN (LCC) packages?", tables)
    assert "RESET is pin 4 on the P (PDIP) package" in two and "RESET is pin 10 on the FN (LCC) package" in two
    # No package named: every package, as before.
    plain = pin_facts("Which pin is RESET?", tables)
    assert "pin 4 (D (SOIC)" in plain and "pin 10 (FN (LCC) package)" in plain


def test_pin_fact_label_is_at_the_end_not_next_to_the_number(tables):
    # Q5 on 6edd946: given "RESET is pin 10 on the FK (LCCC) package [ne555.pdf p.3]. Input ...",
    # llama3.2 answered "RESET is pin 3 on the FK (LCCC) package [ne555.pdf p.3]".
    import re
    fn = pin_facts("On the KT7210M in the FN (LCC) package, which pin number is RESET?", tables)
    line = fn.splitlines()[1]
    assert line.endswith("[kt7210.pdf p.3]") and line.count("[kt7210.pdf p.3]") == 1
    assert re.search(r"pin 10 on the FN \(LCC\) package\. \S", line)
    no_desc = pin_facts("On the KT7210M in the FN (LCC) package, which pin number is VCC?", tables)
    assert no_desc.splitlines()[1].endswith("[kt7210.pdf p.3]")


@pytest.mark.parametrize("question", [
    "What does the RESET pin do?",
    "Is the RESET input active low? So what pin should I pull up?",  # 'So' is not the SO package
    "Which pin is DISCH, and do I need a pullup?",                   # 'pullup' is not a P package
])
def test_questions_without_a_package(question, tables):
    from datasheet_agent.verify import requested_columns
    assert requested_columns(question, tables[0]) == []


def test_pin_from_another_package_is_flagged_when_a_package_is_asked(kt7210, tables):
    q = "On the KT7210M in the FN (LCC) package, which pin number is RESET?"
    wrong = check_answer("RESET is pin 4 [kt7210.pdf p.3]", [kt7210], tables, question=q).warnings
    assert len(wrong) == 1 and "not on the FN (LCC) package the question asks about" in wrong[0]
    for ok in ("RESET is pin 10 [kt7210.pdf p.3]",
               "RESET is pin 10 [kt7210.pdf p.3]. On the D package, RESET is pin 4."):
        assert check_answer(ok, [kt7210], tables, question=q).warnings == [], ok
    # A number that is RESET on no package is still the old warning.
    assert "gives RESET as" in check_answer("RESET is pin 12", [kt7210], tables, question=q).warnings[0]
    # Without a package in the question, any package's number passes, as before.
    assert check_answer("RESET is pin 10", [kt7210], tables, question="Which pin is RESET?").warnings == []


def test_ollama_gets_the_package_line_and_checks_against_it(ollama, kt7210):
    ollama.reply = "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    answer = chat.ask("On the KT7210M in the FN (LCC) package, which pin number is RESET?")
    assert "RESET is pin 10 on the FN (LCC) package." in ollama.requests[0]["messages"][-1]["content"]
    assert len(answer.warnings) == 1 and "FN (LCC)" in answer.warnings[0]


# --- prompt example leakage (evals: Q8 copied "RESET is pin 4" into a current question) ----


def test_system_prompt_states_no_datasheet_fact_to_copy():
    import re
    from datasheet_agent.prompts import LOCAL_SYSTEM_PROMPT
    assert re.search(r"\bpins?\s*\d", LOCAL_SYSTEM_PROMPT, re.I) is None
    assert re.search(r"\d\s*(V|mA|°C)\b", LOCAL_SYSTEM_PROMPT) is None


# --- c8096a3: "pin 8 on the D (SOIC), P (PDIP), ... package is VCC" was not read as a claim ---


def test_pin_number_before_a_package_list_is_checked(kt7210, tables):
    right = "Datasheet facts:\npin 8 on the D (SOIC), P (PDIP), DGK (VSSOP), JD (CERDIP) package is VCC [kt7210.pdf p.3]"
    result = check_answer(right, [kt7210], tables)
    assert result.checks == 1 and result.warnings == []
    wrong = check_answer("pin 7 on the D (SOIC) package is VCC [kt7210.pdf p.3]", [kt7210], tables)
    assert len(wrong.warnings) == 1 and "VCC is pin 7" in wrong.warnings[0]


def test_number_first_pin_claim_is_checked(kt7210, tables):
    # pin-reset-d on 643c905: "4 is the pin number of RESET on the D (SOIC) package." got 0 checks.
    q = "On the KT7210C in the D (SOIC) package, which pin is RESET?"
    right = check_answer("4 is the pin number of RESET on the D (SOIC) package. [kt7210.pdf p.3]",
                         [kt7210], tables, question=q)
    assert right.checks == 1 and right.warnings == []
    wrong = check_answer("10 is the pin number of RESET on the D (SOIC) package. [kt7210.pdf p.3]",
                         [kt7210], tables, question=q)
    assert wrong.checks == 1 and len(wrong.warnings) == 1
    assert check_answer("It runs at 16 V. RESET is low.", [kt7210], tables, question=q).checks == 0


# --- wrong packages, variants, reversed ranges, unrelated numbers: must still warn -----


@pytest.mark.parametrize("answer", [
    "pin 20 on the D (SOIC), P (PDIP) package is VCC [kt7210.pdf p.3]",   # FN's number for D, P
    "pin 4 on the FN (LCC) package is RESET [kt7210.pdf p.3]",            # D's number for FN
    "RESET is pin 4 on the FN (LCC) package [kt7210.pdf p.3]",
    "On the D package, RESET is pin 10.",
])
def test_pin_number_for_the_wrong_named_package(answer, kt7210, tables):
    warnings = check_answer(answer, [kt7210], tables).warnings
    assert len(warnings) == 1 and "package the answer names" in warnings[0], warnings


def test_each_package_mention_goes_with_its_own_claim(kt7210, tables):
    q = "On the KT7210C in the D (SOIC) package, which pin number is RESET?"
    ok = "RESET is pin 4, and on the FN package RESET is pin 10 [kt7210.pdf p.3]"
    assert check_answer(ok, [kt7210], tables, question=q).warnings == []
    swapped = "RESET is pin 10, and on the FN package RESET is pin 4 [kt7210.pdf p.3]"
    assert len(check_answer(swapped, [kt7210], tables, question=q).warnings) == 2


def test_value_from_another_variant_is_flagged(kt7210, tables):
    ratings = parse_ratings(PAGE4, "kt7210.pdf", 4)
    wrong = check_answer("KT7210C ambient temperature max 85 °C [kt7210.pdf p.4]", [kt7210], tables, ratings)
    assert len(wrong.warnings) == 1 and "KT7210I value" in wrong.warnings[0]
    right = check_answer("KT7210I ambient temperature max 85 °C [kt7210.pdf p.4]", [kt7210], tables, ratings)
    assert right.warnings == []
    # Shared rows (no variant) apply to every part.
    assert check_answer("KT7210C output current max ±150 mA [kt7210.pdf p.4]",
                        [kt7210], tables, ratings).warnings == []


@pytest.mark.parametrize("answer", [
    "Recommended supply 15 V to 3 V [kt7210.pdf p.4]",
    "KT7210C 70 0 °C [kt7210.pdf p.4]",
    "Recommended supply: min 15 V, max 3 V [kt7210.pdf p.4]",
    "KT7210M ambient 125 °C – -55 °C [kt7210.pdf p.4]",
])
def test_reversed_ranges_are_flagged(answer, kt7210, tables):
    warnings = check_answer(answer, [kt7210], tables, parse_ratings(PAGE4, "kt7210.pdf", 4)).warnings
    assert any("Reversed range" in w for w in warnings), warnings


@pytest.mark.parametrize("answer", [
    "KT7210M ambient -55 °C to 125 °C [kt7210.pdf p.4]",
    "KT7210C 0 70 °C [kt7210.pdf p.4]",
    "Recommended supply: min 3 V, max 15 V [kt7210.pdf p.4]",
    "Output current ±150 mA [kt7210.pdf p.4]",
])
def test_ordered_ranges_pass(answer, kt7210, tables):
    assert check_answer(answer, [kt7210], tables, parse_ratings(PAGE4, "kt7210.pdf", 4)).warnings == []


def test_unrelated_numbers_are_not_pin_claims(kt7210, tables):
    for text in ("Connect RESET to VCC (pin 8) [kt7210.pdf p.3]",
                 "The FN package has 20 pins [kt7210.pdf p.3]",
                 "RESET is page 4 of the datasheet [kt7210.pdf p.3]"):
        result = check_answer(text, [kt7210], tables)
        assert not any("RESET is pin" in w for w in result.warnings), text


def test_nothing_checkable_is_zero_checks(kt7210, tables):
    result = check_answer("Datasheet facts:\n- Tie it to the supply through a resistor [kt7210.pdf p.3]",
                          [kt7210], tables)
    assert result.checks == 0 and result.warnings == []


def test_table_headers_under_a_page_label_count_as_cited(kt7210, tables):
    # llama3.2 wrote this for the NE555 temperature range (Q10): the label on a line
    # of its own, then the table's header rows. The headers claim nothing.
    answer = "Datasheet facts:\n[kt7210.pdf p.4]\nMIN MAX UNIT\nTA Operating ambient temperature\nKT7210C 0 70 °C [kt7210.pdf p.4]"
    result = check_answer(answer, [kt7210], tables, parse_ratings(PAGE4, "kt7210.pdf", 4))
    assert result.warnings == []
    assert result.checks >= 1


@pytest.mark.parametrize("answer, flagged", [
    # No page label before the headers.
    ("Datasheet facts:\nMIN MAX UNIT\nKT7210C 0 70 °C [kt7210.pdf p.4]", "MIN MAX UNIT"),
    # Under a label, but not text from that page.
    ("Datasheet facts:\n[kt7210.pdf p.4]\nThe reset input overrides all other inputs.", "The reset input overrides all other inputs."),
    # Under a label, but it has a number, so it is a claim and needs its own label.
    ("Datasheet facts:\n[kt7210.pdf p.4]\nTA Operating ambient temperature 0 70", "TA Operating ambient temperature 0 70"),
    # The label only covers lines straight after it, not lines after a cited fact.
    ("Datasheet facts:\n[kt7210.pdf p.4]\nKT7210C 0 70 °C [kt7210.pdf p.4]\nMIN MAX UNIT", "MIN MAX UNIT"),
    # A label for another page doesn't cover this page's headers.
    ("Datasheet facts:\n[kt7210.pdf p.3]\nTA Operating ambient temperature", "TA Operating ambient temperature"),
])
def test_uncited_lines_under_facts_still_warn(answer, flagged, kt7210, tables):
    warnings = check_answer(answer, [kt7210], tables, parse_ratings(PAGE4, "kt7210.pdf", 4)).warnings
    assert f'Listed as a datasheet fact but no page is cited: "{flagged}"' in warnings


# --- answers that paste the excerpts -------------------------------------------------


def test_a_pasted_page_counts_as_copied_excerpts(kt7210, tables):
    # pin-reset-d in evals/results/2026-12-20_225447: page 3 pasted under "Datasheet facts".
    pasted = "Datasheet facts:\n" + "\n".join(PAGE3.splitlines()[:40]) + "\n\nNot verified:\n- Nothing"
    q = "On the KT7210C in the D (SOIC) package, which pin number is RESET?"
    assert copied_excerpts(check_answer(pasted, [kt7210], tables, None, q).warnings)


@pytest.mark.parametrize("answer", [
    # ta-range on 6b73d68: a label with table headers under it, then the cited row.
    "Datasheet facts:\n[kt7210.pdf p.4]\nMIN MAX UNIT\nTA Operating ambient temperature\n"
    "KT7210C 0 70 °C [kt7210.pdf p.4]",
    # Two uncited lines are a slip, not a paste.
    "Datasheet facts:\n- RESET resets the timer.\n- It is active low.\n- RESET is pin 4 [kt7210.pdf p.3]",
])
def test_ordinary_answers_are_not_copied_excerpts(kt7210, tables, answer):
    assert not copied_excerpts(check_answer(answer, [kt7210], tables).warnings)


def test_bare_pin_number_fact_is_checked(kt7210, tables):
    # pin-reset-d on 2026-12-23: "4 [ne555.pdf p.3]" was never checked (0 checks).
    q = "On the KT7210C in the D (SOIC) package, which pin number is RESET?"
    ok = check_answer("Datasheet facts:\n4 [kt7210.pdf p.3]", [kt7210], tables, question=q)
    assert ok.checks == 1 and not ok.warnings
    bad = check_answer("Datasheet facts:\n3 [kt7210.pdf p.3]", [kt7210], tables, question=q)
    assert bad.checks == 1 and bad.warnings


# --- doubt about a checked pin number --------------------------------------------

# Reasoning that llama3.2 wrote next to a correct pin (evals/results/2026-12-22_003557,
# pin-reset-fk; 2026-12-19_015559, pin-reset-d).
DOUBTING = """Datasheet facts:
- RESET is pin 4 on the D (SOIC) package. [kt7210.pdf p.3]
Reasoning:
- Likely, the user should be aware that RESET is active low. The datasheet does not specify a pin number for RESET in the FN (LCC) package, so the user should not assume it is pin 10.
- Likely, the user should verify that the FN package indeed has a pin 10, as the datasheet only confirms the pin number for the D package.
Not verified:
- Nothing"""


def test_doubt_about_a_confirmed_pin_is_removed(kt7210, tables):
    from datasheet_agent.verify import drop_pin_doubts
    result = check_answer(DOUBTING, [kt7210], tables, question="Which pin is RESET on the D package?")
    assert result.pin_confirmed >= 1 and result.warnings == []
    cleaned = drop_pin_doubts(DOUBTING, result)
    assert cleaned == """Datasheet facts:
- RESET is pin 4 on the D (SOIC) package. [kt7210.pdf p.3]
Reasoning:
- Likely, the user should be aware that RESET is active low.
Not verified:
- Nothing"""


def test_doubt_stays_when_the_pin_was_not_confirmed(kt7210, tables):
    from datasheet_agent.verify import drop_pin_doubts
    wrong = DOUBTING.replace("RESET is pin 4 on", "RESET is pin 18 on")
    result = check_answer(wrong, [kt7210], tables, question="Which pin is RESET on the D package?")
    assert result.warnings and drop_pin_doubts(wrong, result) == wrong
    # No pin claim at all: nothing was checked, so nothing is removed.
    none = "Datasheet facts:\n- Nothing found.\nReasoning:\n- Likely the datasheet does not specify a pin."
    assert drop_pin_doubts(none, check_answer(none, [kt7210], tables)) == none


def test_ollama_answer_loses_doubt_about_a_checked_pin_and_keeps_the_original(ollama, kt7210):
    ollama.reply = DOUBTING
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    answer = chat.ask("Which pin is RESET on the D package?")
    assert "does not specify" not in answer.text and "indeed has" not in answer.text
    assert "RESET is pin 4" in answer.text and "active low" in answer.text
    assert answer.unedited_text == DOUBTING
    assert answer.warnings == []
    assert chat.turns[-1][1] == answer.text  # later turns see the cleaned answer


def test_untouched_answer_has_no_unedited_copy(ollama, kt7210):
    ollama.reply = "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]\nReasoning:\n- Likely noise resets it.\nNot verified:\n- Nothing"
    chat = OllamaChat(base_url=ollama.url)
    chat.add_datasheet(kt7210)
    assert chat.ask("Which pin is RESET?").unedited_text is None


# --- LM358, 2026-12-24 21:38: header not read, so "column 1/2" matched no asked package ---

LM358_LIKE = """Pin Functions
NAME NO. I/O DESCRIPTION
OUT1 2 1 O Output
OUT2 17 7 O Output
V+ 20 8 — Positive (highest) supply
IN1+ 5 3 I Noninverting input
"""


def _lm358_table():
    table = parse_pin_table(LM358_LIKE, "lm358.pdf", 3)
    assert table.columns == ["column 1", "column 2"]
    return table


def test_unmatched_package_gives_no_number_to_pick():
    q = "On the LM358 in the P (PDIP) package, which pin number is OUT2?"
    facts = pin_facts(q, [_lm358_table()])
    assert "not known" in facts and "17" not in facts and "column 1" not in facts


def test_unmatched_package_pin_is_not_confirmed():
    table = _lm358_table()
    q = "On the LM358 in the D (SOIC) package, which pin number is V+, the positive supply?"
    for answer in ("V+ is pin 20 in the D (SOIC) package [lm358.pdf p.3].", "V+ is pin 8 [lm358.pdf p.3]."):
        r = check_answer(answer, [], [table], question=q)
        assert r.pin_confirmed == 0 and len(r.warnings) == 1 and "could not be matched" in r.warnings[0]


def test_unambiguous_pin_still_checked_when_columns_unmatched():
    table = parse_pin_table(LM358_LIKE.replace("OUT1 2 1", "OUT1 4 4"), "lm358.pdf", 3)
    q = "On the LM358 in the D (SOIC) package, which pin number is OUT1?"
    assert check_answer("OUT1 is pin 4 [lm358.pdf p.3].", [], [table], question=q).pin_confirmed == 1


# --- LM358 page 3 as pypdf extracts it (Duy's screenshot, 2026-12-24) ---

LM358_PAGE3 = """4 Pin Configuration and Functions
Table 4-1. Pin Functions
PIN
I/O DESCRIPTION
NAME LCCC(1) SOIC, SOT23-8, VSSOP, CDIP, PDIP, SO, TSSOP, CFP(1)
IN1– 5 2 I Negative input
IN1+ 7 3 I Positive input
IN2– 15 6 I Negative input
IN2+ 12 5 I Positive input
OUT1 2 1 O Output
OUT2 17 7 O Output
V– 10 4 – Negative (lowest) supply or ground (for single- supply operation)
NC 1, 3, 4, 6, 8, 9, 11, 13, 14, 16, 18, 19 – – No internal connection
V+ 20 8 – Positive (highest) supply
(1) For a listing of which devices are available in what packages, see Section 3.
"""


def test_lm358_header_and_rows():
    table = parse_pin_table(LM358_PAGE3, "lm358.pdf", 3)
    assert table.columns == ["LCCC", "SOIC, SOT23-8, VSSOP, CDIP, PDIP, SO, TSSOP, CFP"]
    assert table.get("OUT2").numbers == ("17", "7") and table.get("V+").numbers == ("20", "8")
    assert table.get("IN1–").numbers == ("5", "2")


def test_lm358_questions_use_the_right_column():
    tables = [parse_pin_table(LM358_PAGE3, "lm358.pdf", 3)]
    d = pin_facts("On the LM358 in the P (PDIP) package, which pin number is OUT2?", tables)
    assert "OUT2 is pin 7 on the" in d and "17" not in d
    fk = pin_facts("On the LM158 in the FK (LCCC) package, which pin number is OUT1?", tables)
    assert "OUT1 is pin 2 on the LCCC package" in fk
    q = "On the LM358 in the D (SOIC) package, which pin number is V+, the positive supply?"
    wrong = check_answer("V+ is pin 20 in the D (SOIC) package [lm358.pdf p.3].", [], tables, question=q)
    assert wrong.warnings and "LCCC" in wrong.warnings[0]
    assert check_answer("V+ is pin 8 [lm358.pdf p.3].", [], tables, question=q).pin_confirmed == 1


# --- SN74HC595 page 3 (Duy's pypdf output, 2026-12-24 23:44): first column is SOIC/PDIP, second is LCCC,
# the reverse of LM358, and the header is a lone NAME line followed by wrapped package lines ---

SN74HC595_PAGE3 = """5 Pin Configuration and Functions
Table 5-1. Pin Functions
PIN
I/O(1) DESCRIPTION
NAME
SOIC, PDIP,
SO, CDIP,
SSOP, or
TSSOP
LCCC
GND 8 10 — Ground Pin
OE 13 17 I Output Enable
QA 15 19 O QA Output
QB 1 2 O QB Output
QC 2 3 O QC Output
RCLK 12 14 I RCLK Input
SRCLR 10 13 I SRCLR Input
NC —
1
— No Connection
16
11
16
VCC — 20 — Power Pin
(1) Signal Types: I = Input, O = Output, I/O = Input or Output.
"""


def test_sn74hc595_header_is_read_in_its_own_order():
    table = parse_pin_table(SN74HC595_PAGE3, "sn74hc595.pdf", 3)
    assert table.columns == ["SOIC, PDIP, SO, CDIP, SSOP, TSSOP", "LCCC"]
    assert table.get("RCLK").numbers == ("12", "14")


def test_sn74hc595_questions_use_the_right_column():
    tables = [parse_pin_table(SN74HC595_PAGE3, "sn74hc595.pdf", 3)]
    n = pin_facts("On the SN74HC595 in the N (PDIP) package, which pin number is QB?", tables)
    assert "QB is pin 1 on the PDIP package" in n
    d = pin_facts("On the SN74HC595 in the D (SOIC) package, which pin number is RCLK?", tables)
    assert "RCLK is pin 12 on the SOIC package" in d and "14" not in d
    fk = pin_facts("On the SN54HC595 in the FK (LCCC) package, which pin number is SRCLR?", tables)
    assert "SRCLR is pin 13 on the LCCC package" in fk
    q = "On the SN74HC595 in the D (SOIC) package, which pin number is RCLK?"
    assert check_answer("RCLK is pin 12 [sn74hc595.pdf p.3].", [], tables, question=q).pin_confirmed == 1
    assert check_answer("RCLK is pin 14 [sn74hc595.pdf p.3].", [], tables, question=q).warnings


def test_lm358_out1_soic_is_pin_1_not_the_lccc_pin():
    tables = [parse_pin_table(LM358_PAGE3, "lm358.pdf", 3)]
    q = "On the LM358 in the D (SOIC) package, which pin number is OUT1, the output of the first amplifier?"
    assert "OUT1 is pin 1 on the SOIC package" in pin_facts(q, tables)
    assert check_answer("OUT1 is pin 1 [lm358.pdf p.3].", [], tables, question=q).pin_confirmed == 1
    assert check_answer("OUT1 is pin 2 [lm358.pdf p.3].", [], tables, question=q).warnings


# --- 2026-12-25 suite: llama3.2 answered with the other package's number, which sat in the raw table row ---

def _excerpt(question, page_text, doc, tables):
    return without_asked_pin_rows(page_text, doc, 3, question, tables)


def test_asked_pin_row_loses_the_other_packages_number_lm358():
    tables = [parse_pin_table(LM358_PAGE3, "lm358.pdf", 3)]
    q = "On the LM358 in the D (SOIC) package, which pin number is OUT1, the output of the first amplifier?"
    facts, excerpt = pin_facts(q, tables), _excerpt(q, LM358_PAGE3, "lm358.pdf", tables)
    assert "OUT1 is pin 1 on the SOIC package" in facts and "pin 2" not in facts
    assert "OUT1 (pin number: see CHECKED FACTS) O Output" in excerpt
    assert "OUT1 2 1" not in excerpt
    assert "OUT2 17 7 O Output" in excerpt  # rows the question does not ask about stay


def test_asked_pin_row_loses_the_other_packages_number_sn74hc595():
    tables = [parse_pin_table(SN74HC595_PAGE3, "sn74hc595.pdf", 3)]
    for q, name, raw, other in (
        ("On the SN74HC595 in the N (PDIP) package, which pin number is QB?", "QB", "QB 1 2", "pin 2"),
        ("On the SN74HC595 in the D (SOIC) package, which pin number is RCLK?", "RCLK", "RCLK 12 14", "pin 14"),
    ):
        facts, excerpt = pin_facts(q, tables), _excerpt(q, SN74HC595_PAGE3, "sn74hc595.pdf", tables)
        assert other not in facts
        assert raw not in excerpt and f"{name} (pin number: see CHECKED FACTS)" in excerpt
        assert "QC 2 3 O QC Output" in excerpt


def test_pin_rows_stay_when_no_pin_is_asked_or_page_differs():
    tables = [parse_pin_table(LM358_PAGE3, "lm358.pdf", 3)]
    q = "What is the maximum supply voltage?"
    assert _excerpt(q, LM358_PAGE3, "lm358.pdf", tables) == LM358_PAGE3
    other_page = "On the LM358 in the D (SOIC) package, which pin number is OUT1?"
    assert without_asked_pin_rows(LM358_PAGE3, "lm358.pdf", 4, other_page, tables) == LM358_PAGE3


def test_the_model_prompt_has_only_the_asked_packages_number(make_pdf):
    from datasheet_agent.local import OllamaChat
    from datasheet_agent.library import load_datasheet
    chat = OllamaChat(base_url="http://127.0.0.1:9")
    chat.add_datasheet(load_datasheet(make_pdf("lm358.pdf", ["LM358", "x", LM358_PAGE3])))
    q = "On the LM358 in the D (SOIC) package, which pin number is OUT1, the output of the first amplifier?"
    prompt = chat.build_messages(q, chat.find_passages(q))[-1]["content"]
    assert "OUT1 is pin 1 on the SOIC package" in prompt
    assert "OUT1 2 1" not in prompt and "LCCC" not in prompt.split("Datasheet excerpts")[0]
