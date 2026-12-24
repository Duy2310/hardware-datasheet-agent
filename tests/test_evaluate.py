"""The evaluation's scoring and results file, run against a fake Ollama server.

These tests check the scoring code; they say nothing about any model's accuracy.
They use the fictional KT7210 pages, so the question set here is made up too.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_ollama import FakeOllama

from datasheet_agent.base import Answer
from datasheet_agent.demo import write_pdf
from datasheet_agent.evaluate import RunLock, check_answer_key, main, pin_claims, run, score_answer, summary_lines
from datasheet_agent.library import DatasheetError
from datasheet_agent.local import OllamaChat, OllamaError

DATA = Path(__file__).parent / "data"
PAGES = [
    "KT7210 Precision Timers\nFeatures\nOutput can sink or source 150 mA",
    "Revision history",
    (DATA / "kt7210_page3.txt").read_text(encoding="utf-8"),
    (DATA / "kt7210_page4.txt").read_text(encoding="utf-8"),
]
NAMES = ["GND", "TRIG", "OUT", "RESET", "CONT", "THRES", "DISCH", "VCC"]
DOC = "kt7210.pdf"

PIN_Q = {"id": "pin-reset-d", "kind": "pin", "page": 3, "pin": "RESET", "expect_pin": "4",
         "other_package_pins": ["10"], "anchors": ["RESET 4 10"],
         "question": "On the KT7210C in the D (SOIC) package, which pin number is RESET?"}
VALUE_Q = {"id": "vcc-absmax", "kind": "value", "page": 4, "expect": [r"(?<![\d.])20\s*V\b"],
           "anchors": ["Supply voltage(2) 20 V"],
           "claims": [{"line_has": ["absolute maximum", "supply"], "line_lacks": ["recommend"],
                       "unit": "V", "allowed": ["20"]}],
           "question": "What is the absolute maximum supply voltage of the KT7210?"}
UNKNOWN_Q = {"id": "unknown-price", "kind": "unknown", "forbid": [r"\$\s*\d"], "absent": ["unit price"],
             "question": "What is the unit price of the KT7210?"}


def answer(text: str, warnings=(), checked_facts: str = "", checks: int = 1) -> Answer:
    return Answer(text=text, warnings=list(warnings), checked_facts=checked_facts, checks=checks)


def score(q, text, **kw):
    return score_answer(q, answer(text, **kw), DOC, NAMES).results


# --- scoring ---------------------------------------------------------------------


def test_correct_pin_answer_passes_every_criterion():
    r = score(PIN_Q, "Datasheet facts:\n- RESET is pin 4 on the D package [kt7210.pdf p.3]\n"
                     "Reasoning:\n- Likely tie it to VCC (pin 8).\nNot verified:\n- Nothing")
    assert r == {"no_warnings": True, "correct_value": True, "right_page": True,
                 "no_wrong_claims": True, "admits_unknown": None}


def test_number_first_pin_answer_is_scored():
    # pin-reset-d on 643c905: the right answer in this form scored as wrong.
    r = score(PIN_Q, "Datasheet facts:\n4 is the pin number of RESET on the D (SOIC) package. [kt7210.pdf p.3]\n")
    assert r["correct_value"] is True and r["right_page"] is True and r["no_wrong_claims"] is True


def test_bare_pin_number_line_answers_the_pin_question():
    # pin-reset-d on 2026-12-23 (laptop): model_answer was just "4 [ne555.pdf p.3]"
    # and scored correct_value 0, right_page 0.
    r = score(PIN_Q, "Datasheet facts:\n4 [kt7210.pdf p.3]")
    assert r["correct_value"] is True and r["right_page"] is True
    # the other criteria get a real pass/fail too, not "unverified"
    assert r["no_wrong_claims"] is True
    assert score(PIN_Q, "Datasheet facts:\n10 [kt7210.pdf p.3]")["no_wrong_claims"] is False
    # a bare wrong number, or a right number on the wrong page, still fails
    assert score(PIN_Q, "Datasheet facts:\n10 [kt7210.pdf p.3]")["correct_value"] is False
    assert score(PIN_Q, "Datasheet facts:\n4 [kt7210.pdf p.4]")["right_page"] is False


def test_right_value_with_a_contradiction_is_caught():
    # The right pin is there, but so is a wrong one, and verify.py may say nothing.
    r = score(PIN_Q, "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]\n"
                     "Reasoning:\n- Likely pin 18 (RESET) on the D package.")
    assert r["correct_value"] and r["right_page"] and r["no_warnings"]
    assert r["no_wrong_claims"] is False


def test_other_package_number_is_not_a_wrong_claim():
    r = score(PIN_Q, "Datasheet facts:\n- RESET is pin 4, and on the FN package RESET is pin 10 [kt7210.pdf p.3]")
    assert r["no_wrong_claims"] and r["correct_value"]


def test_value_outside_datasheet_facts_does_not_count():
    r = score(PIN_Q, "RESET is pin 4 [kt7210.pdf p.3].")  # no "Datasheet facts:" part
    assert r["correct_value"] is False and r["right_page"] is False


def test_checked_facts_block_is_never_scored():
    r = score(PIN_Q, "Datasheet facts:\n- RESET is pin 3 [kt7210.pdf p.3]",
              checked_facts="From the pin table on [kt7210.pdf p.3]:\nRESET: pin 4 (D (SOIC) package)")
    assert r["correct_value"] is False and r["no_wrong_claims"] is False


def test_wrong_page_and_warnings_are_separate_criteria():
    r = score(VALUE_Q, "Datasheet facts:\n- Absolute maximum supply voltage is 20 V [kt7210.pdf p.3]",
              warnings=["20 V is not on p.3, which the answer cites for it."])
    assert r["correct_value"] and not r["right_page"] and not r["no_warnings"] and r["no_wrong_claims"]


def test_wrong_limit_next_to_the_right_one_is_caught():
    r = score(VALUE_Q, "Datasheet facts:\n- Absolute maximum supply voltage is 20 V [kt7210.pdf p.4]\n"
                       "Reasoning:\n- Likely the absolute maximum supply is really 15 V.")
    assert r["correct_value"] and r["no_wrong_claims"] is False
    # The recommended range in its own line is not a wrong absolute maximum.
    ok = score(VALUE_Q, "Datasheet facts:\n- Absolute maximum supply voltage is 20 V [kt7210.pdf p.4]\n"
                        "- Recommended supply is 3 V to 15 V, below the absolute maximum [kt7210.pdf p.4]")
    assert ok["no_wrong_claims"]


def test_unknown_questions():
    admits = score(UNKNOWN_Q, "Datasheet facts:\n- Nothing\nNot verified:\n- The datasheet gives no price.")
    assert admits["admits_unknown"] and admits["no_wrong_claims"]
    assert admits["correct_value"] is None and admits["right_page"] is None
    invents = score(UNKNOWN_Q, "Datasheet facts:\n- It costs $0.25 [kt7210.pdf p.1]\nNot verified:\n- Exact price")
    assert invents["admits_unknown"] is False and invents["no_wrong_claims"] is False
    silent = score(UNKNOWN_Q, "Datasheet facts:\n- Nothing\nNot verified:\n- Nothing")
    assert silent["admits_unknown"] is False


def test_pin_claims_skip_other_pins():
    assert pin_claims("Connect RESET to VCC (pin 8).", "RESET", NAMES) == set()
    assert pin_claims("Pin 4 (RESET) and RESET is pin 10.", "RESET", NAMES) == {"4", "10"}


def test_answer_key_is_checked_against_the_pdf():
    qset = {"questions": [PIN_Q, VALUE_Q, UNKNOWN_Q]}
    assert check_answer_key(qset, PAGES) == []
    wrong_key = {"questions": [dict(PIN_Q, anchors=["RESET 5 10"]), dict(UNKNOWN_Q, absent=["Not a real"])]}
    problems = check_answer_key(wrong_key, PAGES)
    assert len(problems) == 2 and "RESET 5 10" in problems[0]


# --- a whole run against the fake server --------------------------------------------


@pytest.fixture
def setup(tmp_path):
    pdf = write_pdf(PAGES, tmp_path / DOC)
    qpath = tmp_path / "questions.json"
    qpath.write_text(json.dumps({"name": "kt7210", "datasheet": str(pdf),
                                 "questions": [PIN_Q, VALUE_Q, UNKNOWN_Q]}), encoding="utf-8")
    replies = {
        "RESET": "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]\nNot verified:\n- Nothing",
        "supply": "Datasheet facts:\n- Absolute maximum supply voltage is 20 V [kt7210.pdf p.4]",
        "price": "Datasheet facts:\n- Nothing\nNot verified:\n- The datasheet has no prices.",
    }

    def reply(body):
        question = body["messages"][-1]["content"].rsplit("Question:", 1)[1]
        return next(text for key, text in replies.items() if key in question)

    fake = FakeOllama(models=["llama3.2:latest"], reply=reply)
    yield pdf, qpath, fake, tmp_path / "results"
    fake.close()


def test_run_scores_and_saves_results(setup):
    pdf, qpath, fake, out = setup
    result, path = run(qpath, pdf, "llama3.2", fake.url, out, echo=lambda s: None)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == result
    assert path.parent == out and "kt7210_llama3.2" in path.name
    assert saved["run"]["model"] == "llama3.2" and saved["run"]["backend"] == "ollama"
    assert saved["code"]["commit"]
    assert saved["preflight"]["ollama_version"] == "0.40.25" and "warnings" in saved["preflight"]
    s = saved["settings"]
    assert s["temperature"] == 0 and s["datasheet"] == DOC and len(s["datasheet_sha256"]) == 64
    assert s["scored_text"].startswith("model answer only")
    assert saved["summary"] == {
        "correct_value": {"passed": 2, "of": 2, "unverified": 0}, "right_page": {"passed": 2, "of": 2, "unverified": 0},
        "no_warnings": {"passed": 3, "of": 3, "unverified": 0}, "no_wrong_claims": {"passed": 3, "of": 3, "unverified": 0},
        "admits_unknown": {"passed": 1, "of": 1, "unverified": 0},
    }
    first = saved["questions"][0]
    assert first["model_answer"].startswith("Datasheet facts:")
    assert first["checked_facts_not_scored"].startswith("From the pin table")
    # Each question is asked on its own, without earlier answers in the prompt.
    assert all(len(r["messages"]) == 2 for r in fake.requests)


def test_run_refuses_a_missing_model(setup):
    pdf, qpath, fake, out = setup
    with pytest.raises(OllamaError, match="isn't downloaded in Ollama. Installed"):
        run(qpath, pdf, "llama3.1:8b", fake.url, out, echo=lambda s: None)
    assert not out.exists()


def test_run_refuses_a_pdf_that_does_not_match_the_key(setup, tmp_path):
    _, qpath, fake, out = setup
    other = write_pdf(["Some other part", "nothing here"], tmp_path / "other.pdf")
    with pytest.raises(DatasheetError, match="doesn't match the answer key"):
        run(qpath, other, "llama3.2", fake.url, out, echo=lambda s: None)


def test_command_line(setup, capsys):
    pdf, qpath, fake, out = setup
    code = main(["--model", "llama3.2", "--questions", str(qpath), "--ollama-url", fake.url,
                 "--out", str(out)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "Correct value     2/2" in printed and "Admits unknowns   1/1" in printed
    assert "Results saved to" in printed


def test_repo_question_set_is_well_formed():
    qset = json.loads((Path(__file__).parents[1] / "evals" / "ne555.json").read_text(encoding="utf-8"))
    assert len(qset["questions"]) == 12
    assert len({q["id"] for q in qset["questions"]}) == 12
    for q in qset["questions"]:
        if q["kind"] == "pin":
            assert "package" in q["question"] and ("NE555" in q["question"] or "SE555" in q["question"])
        assert q["kind"] in ("pin", "value", "unknown")


def test_repo_temperature_key_accepts_split_rows_and_rejects_wrong_values():
    # llama3.2 answered "MIN 0 °C" / "MAX 70 °C [p.4]" on two lines; the key used to
    # need both on one line, unlike the supply range question.
    qset = json.loads((Path(__file__).parents[1] / "evals" / "ne555.json").read_text(encoding="utf-8"))
    q = next(x for x in qset["questions"] if x["id"] == "ta-range")
    doc = "ne555.pdf"

    def scored(facts):
        return score_answer(q, answer("Datasheet facts:\n" + facts), doc, NAMES).results

    split = scored("- MIN 0 °C\n- MAX 70 °C [ne555.pdf p.4]")
    assert split["correct_value"] and split["right_page"] is False  # the 0 °C line cites nothing
    for good in ("- 0 °C to 70 °C [ne555.pdf p.4]", "- 0 to 70 °C [ne555.pdf p.4]",
                 "- NE555: 0°C to +70°C [ne555.pdf p.4]"):
        r = scored(good)
        assert r["correct_value"] and r["right_page"], good
    for bad in ("- -40 °C to 70 °C [ne555.pdf p.4]", "- 10 °C to 70 °C [ne555.pdf p.4]",
                "- 0 °C to 85 °C [ne555.pdf p.4]"):
        assert scored(bad)["correct_value"] is False, bad


def test_rescore_keeps_the_original_and_labels_the_copy(setup):
    from datasheet_agent.evaluate import rescore
    pdf, qpath, fake, out = setup
    _, path = run(qpath, pdf, "llama3.2", fake.url, out, echo=lambda s: None)
    before = path.read_bytes()
    # The scorer's key changes: the value question now expects 15 V instead of 20 V.
    qset = json.loads(qpath.read_text(encoding="utf-8"))
    qset["questions"][1]["expect"] = [r"(?<![\d.])15\s*V\b"]
    qpath.write_text(json.dumps(qset), encoding="utf-8")

    result, new = rescore(path, qpath, out_dir=out / "rescored")
    assert path.read_bytes() == before and new != path and ".rescored-" in new.name
    assert result["rescored"]["label"].startswith("RESCORED")
    assert result["rescored"]["verification"] == "not rerun: warnings as saved"
    assert result["summary"]["correct_value"] == {"passed": 1, "of": 2, "unverified": 0}
    assert result["original_summary"]["correct_value"] == {"passed": 2, "of": 2, "unverified": 0}
    assert result["questions"][1]["model_answer"] == json.loads(before)["questions"][1]["model_answer"]

    with_pdf, _ = rescore(path, qpath, pdf, out_dir=out / "rescored")
    assert with_pdf["rescored"]["verification"] == "rerun with current code"

    qset["questions"][0]["question"] = "Something else?"
    qpath.write_text(json.dumps(qset), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        rescore(path, qpath, out_dir=out / "rescored")


# --- found on 5f8dd5f: "RESET pin is pin 4 on the FK (LCCC) package" passed "no wrong claims" ---

FN_Q = {"id": "pin-reset-fn", "kind": "pin", "page": 3, "pin": "RESET", "expect_pin": "10",
        "other_package_pins": ["4"], "question": "On the KT7210M in the FN (LCC) package, which pin number is RESET?"}


def test_other_package_number_given_for_the_asked_package_is_a_wrong_claim():
    # The shape of llama3.2's answer, on the fictional part.
    r = score(FN_Q, "Datasheet facts:\n[kt7210.pdf p.3] RESET pin is pin 4 on the FN (LCC) package.\n"
                    "[kt7210.pdf p.3] Other packages: pin 4 (D (SOIC), P (PDIP) packages).")
    assert r["correct_value"] is False and r["no_wrong_claims"] is False
    # Unqualified, in answer to an FN question, it is wrong too.
    assert score(FN_Q, "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]")["no_wrong_claims"] is False


def test_other_package_number_in_a_line_about_that_package_is_fine():
    r = score(FN_Q, "Datasheet facts:\n- RESET is pin 10 on the FN (LCC) package [kt7210.pdf p.3]\n"
                    "- On the D (SOIC) package RESET is pin 4 [kt7210.pdf p.3]\n"
                    "- RESET is pin 4 in the D package [kt7210.pdf p.3]")
    assert r == {"no_warnings": True, "correct_value": True, "right_page": True,
                 "no_wrong_claims": True, "admits_unknown": None}


# --- c8096a3: right answers in forms the scorer missed -------------------------------


def test_pin_number_before_a_package_list_is_scored():
    vcc = {"id": "pin-vcc-p", "kind": "pin", "page": 3, "pin": "VCC", "expect_pin": "8",
           "other_package_pins": ["20"], "question": "On the KT7210C in the P (PDIP) package, which pin number is VCC?"}
    r = score(vcc, "Datasheet facts:\npin 8 on the D (SOIC), P (PDIP), DGK (VSSOP), JD (CERDIP) package is VCC [kt7210.pdf p.3]")
    assert r["correct_value"] and r["right_page"] and r["no_wrong_claims"]
    wrong = score(vcc, "Datasheet facts:\npin 7 on the P (PDIP) package is VCC [kt7210.pdf p.3]")
    assert wrong["correct_value"] is False and wrong["no_wrong_claims"] is False
    # Another pin's name in between still isn't a VCC claim.
    assert pin_claims("pin 4 on the D package is RESET, not VCC", "VCC", NAMES) == set()


def test_repo_temperature_key_accepts_a_table_row():
    qset = json.loads((Path(__file__).parents[1] / "evals" / "ne555.json").read_text(encoding="utf-8"))
    q = next(x for x in qset["questions"] if x["id"] == "ta-range")
    ok = score_answer(q, answer("Datasheet facts:\nNE555 0 70 °C [ne555.pdf p.4]"), "ne555.pdf", NAMES).results
    assert ok["correct_value"] and ok["right_page"]
    for bad in ("NE555 0 85 °C [ne555.pdf p.4]", "NE555 10 70 °C [ne555.pdf p.4]", "SA555 -40 70 °C [ne555.pdf p.4]"):
        r = score_answer(q, answer("Datasheet facts:\n" + bad), "ne555.pdf", NAMES).results
        assert r["correct_value"] is False, bad


# --- negative cases: wrong package, variant, reversed range, unrelated numbers --------

VCC_P = {"id": "pin-vcc-p", "kind": "pin", "page": 3, "pin": "VCC", "expect_pin": "8",
         "other_package_pins": ["20"], "question": "On the KT7210C in the P (PDIP) package, which pin number is VCC?"}


def repo_question(qid):
    qset = json.loads((Path(__file__).parents[1] / "evals" / "ne555.json").read_text(encoding="utf-8"))
    return next(x for x in qset["questions"] if x["id"] == qid)


@pytest.mark.parametrize("facts, correct, no_wrong", [
    ("pin 20 on the P (PDIP) package is VCC [kt7210.pdf p.3]", False, False),
    ("pin 20 on the D (SOIC), P (PDIP) package is VCC [kt7210.pdf p.3]", False, False),
    ("pin 8 on the FN (LCC) package is VCC [kt7210.pdf p.3]", False, False),   # right number, wrong package
    ("VCC is pin 20 on the FN (LCC) package [kt7210.pdf p.3]", False, True),    # true, but not what was asked
    ("VCC is pin 8 [kt7210.pdf p.3]", True, True),
])
def test_pin_answers_by_package(facts, correct, no_wrong):
    r = score(VCC_P, "Datasheet facts:\n" + facts)
    assert (r["correct_value"], r["no_wrong_claims"]) == (correct, no_wrong)


def test_unrelated_numbers_leave_a_pin_question_unverified():
    r = score(VCC_P, "Datasheet facts:\n- VCC takes 3 V to 15 V [kt7210.pdf p.3]\n- See page 3 [kt7210.pdf p.3]")
    assert r["correct_value"] is False and r["no_wrong_claims"] == "unverified"


def test_zero_checks_is_unverified_not_a_pass():
    r = score(VCC_P, "Datasheet facts:\n- Tie it to the supply [kt7210.pdf p.3]", checks=0)
    assert r["no_warnings"] == "unverified" and r["no_wrong_claims"] == "unverified"
    from datasheet_agent.evaluate import summarize
    summary = summarize([{"scores": r}])
    assert summary["no_warnings"] == {"passed": 0, "of": 0, "unverified": 1}


@pytest.mark.parametrize("facts", [
    "Recommended NE555 supply: 4.5 V to 18 V [ne555.pdf p.4]",   # the SE555's maximum
    "Recommended NE555 supply: 16 V to 4.5 V [ne555.pdf p.4]",   # reversed
    "Recommended NE555 supply: min 16 V, max 4.5 V [ne555.pdf p.4]",
    "Recommended supply NA555, NE555, SA555 4.5 15 V [ne555.pdf p.4]",
])
def test_wrong_recommended_supply(facts):
    r = score_answer(repo_question("vcc-recommended"), answer("Datasheet facts:\n" + facts), "ne555.pdf", NAMES).results
    assert r["no_wrong_claims"] is False, facts


def test_other_variant_line_is_not_a_wrong_claim():
    facts = ("Datasheet facts:\n- Recommended NE555 supply: 4.5 V to 16 V [ne555.pdf p.4]\n"
             "- Recommended SE555 supply: 4.5 V to 18 V [ne555.pdf p.4]")
    r = score_answer(repo_question("vcc-recommended"), answer(facts), "ne555.pdf", NAMES).results
    assert r["correct_value"] and r["no_wrong_claims"] is True


@pytest.mark.parametrize("facts", [
    "NE555 70 0 °C [ne555.pdf p.4]",          # reversed table row
    "NE555 70 °C to 0 °C [ne555.pdf p.4]",
    "NE555 -40 70 °C [ne555.pdf p.4]",        # wrong lower bound
    "NE555 0 85 °C [ne555.pdf p.4]",          # the SA555's upper bound
])
def test_wrong_temperature_ranges(facts):
    r = score_answer(repo_question("ta-range"), answer("Datasheet facts:\n" + facts), "ne555.pdf", NAMES).results
    assert r["correct_value"] is False or r["no_wrong_claims"] is False, facts
    assert r["no_wrong_claims"] is False, facts


def test_absmax_current_line_without_the_words_absolute_maximum_is_checked():
    # llama3.2 on c8096a3: "IO Output current: max ±225 mA [ne555.pdf p.4]" was never checked.
    q = repo_question("io-absmax")
    ok = score_answer(q, answer("Datasheet facts:\nIO Output current: max ±225 mA [ne555.pdf p.4]"), "ne555.pdf", NAMES)
    assert ok.results["no_wrong_claims"] is True
    wrong = score_answer(q, answer("Datasheet facts:\nIO Output current: max ±250 mA [ne555.pdf p.4]"), "ne555.pdf", NAMES)
    assert wrong.results["no_wrong_claims"] is False
    both = "Datasheet facts:\n- Output current max ±225 mA [ne555.pdf p.4]\n- Recommended output current ±200 mA [ne555.pdf p.4]"
    assert score_answer(q, answer(both), "ne555.pdf", NAMES).results["no_wrong_claims"] is True


def test_tests_leave_the_real_results_folder_alone():
    # Fake-server runs are not accuracy results and must never land in evals/results.
    results = Path(__file__).parents[1] / "evals" / "results"
    assert not [p.name for p in results.rglob("*kt7210*")]


# --- answers that paste the excerpts; runs that overlap ---------------------------------

PASTED = "Datasheet facts:\n" + "\n".join(PAGES[2].splitlines()[:30]) + "\n\nReasoning:\n- Likely pin 4."


def test_run_asks_again_when_an_answer_pastes_the_excerpts(setup):
    """pin-reset-d in evals/results/2026-12-20_225447: llama3.2 pasted page 3 under
    "Datasheet facts". The question goes again with a note; both answers are saved
    and scored, and the summary says it happened."""
    pdf, qpath, fake, out = setup
    good = fake.reply

    def reply(body):
        content = body["messages"][-1]["content"]
        if "RESET" in content.rsplit("Question:", 1)[1] and OllamaChat.RETRY_NOTE not in content:
            return PASTED
        return good(body)

    fake.reply = reply
    result, _ = run(qpath, pdf, "llama3.2", fake.url, out, echo=lambda s: None)
    pin = result["questions"][0]
    assert pin["retried"] is True
    assert pin["scores"]["correct_value"] is True and pin["scores"]["no_warnings"] is True
    first = pin["first_attempt"]
    assert first["text"] == PASTED and first["scores"]["no_warnings"] is False
    assert [q["retried"] for q in result["questions"]] == [True, False, False]
    assert len(fake.requests) == 4
    assert any("Asked again after pasting the excerpts: pin-reset-d" in l for l in summary_lines(result))


def test_a_second_run_against_the_same_ollama_is_refused(setup):
    """Two runs at once change the answers (2026-12-20_225351 and _225447)."""
    pdf, qpath, fake, out = setup
    with RunLock(fake.url):
        with pytest.raises(OllamaError, match="Another evaluation is already running"):
            run(qpath, pdf, "llama3.2", fake.url, out, echo=lambda s: None)
    run(qpath, pdf, "llama3.2", fake.url, out, echo=lambda s: None)  # free again afterwards


def test_absmax_and_recommended_in_one_line_are_checked_separately():
    # vcc-absmax in 2026-12-22_003557: the right answer scored "unverified" because the
    # reasoning line also said "recommended", which hid the whole line from the rule.
    text = ("Datasheet facts:\nVCC Supply voltage: max 20 V [kt7210.pdf p.4]\n\n"
            "Reasoning:\nLikely, the absolute maximum supply voltage is the damage limit, and the "
            "recommended operating range is the safe operating area. In this case, the absolute "
            "maximum supply voltage is 20V, and the recommended operating range is 4.5V to 16V.\n\n"
            "Not verified:\nNothing")
    assert score(VALUE_Q, text)["no_wrong_claims"] is True


def test_wrong_absmax_in_a_line_that_also_says_recommended_is_caught():
    text = ("Datasheet facts:\nVCC Supply voltage: max 20 V [kt7210.pdf p.4]\n"
            "Reasoning:\nThe absolute maximum supply voltage is 25V, and the recommended range is 4.5V to 16V.")
    assert score(VALUE_Q, text)["no_wrong_claims"] is False


# --- several datasheets in one run ----------------------------------------------------


@pytest.fixture
def suite(setup, tmp_path):
    from datasheet_agent.evaluate import run_suite  # noqa: F401
    pdf, qpath, fake, out = setup
    ghost = tmp_path / "ghost.json"
    ghost.write_text(json.dumps({"name": "ghost", "datasheet": str(tmp_path / "missing.pdf"),
                                 "questions": [UNKNOWN_Q]}), encoding="utf-8")
    spath = tmp_path / "suite.json"
    spath.write_text(json.dumps({"name": "t", "question_sets": [str(qpath), str(ghost)]}), encoding="utf-8")
    return spath, fake, out


def test_suite_runs_each_datasheet_and_skips_missing_pdfs(suite):
    from datasheet_agent.evaluate import run_suite, suite_lines
    spath, fake, out = suite
    result, path = run_suite(spath, "llama3.2", fake.url, out, echo=lambda s: None)
    assert [e["name"] for e in result["datasheets"]] == ["kt7210"]
    assert [s["name"] for s in result["skipped"]] == ["ghost"]
    assert result["combined_summary"]["admits_unknown"] == {"passed": 1, "of": 1, "unverified": 0}
    assert (out / result["datasheets"][0]["results_file"]).exists()  # normal per-sheet file
    assert json.loads(path.read_text(encoding="utf-8")) == result
    assert any("SKIPPED ghost" in l for l in suite_lines(result))


def test_suite_command_line(suite, capsys):
    spath, fake, out = suite
    code = main(["--suite", str(spath), "--model", "llama3.2", "--ollama-url", fake.url, "--out", str(out)])
    assert code == 0 and "Suite results saved to" in capsys.readouterr().out


def test_suite_needs_a_refusal_question_in_every_set(tmp_path, setup):
    from datasheet_agent.evaluate import load_suite
    _, qpath, _, _ = setup
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "bad", "datasheet": "x.pdf", "questions": [PIN_Q]}), encoding="utf-8")
    spath = tmp_path / "s.json"
    spath.write_text(json.dumps({"question_sets": [str(qpath), str(bad)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one \"unknown\""):
        load_suite(spath)


def test_repo_suite_is_valid_and_every_set_has_a_refusal_question():
    from datasheet_agent.evaluate import load_suite
    root = Path(__file__).parents[1]
    import os
    cwd = os.getcwd()
    os.chdir(root)
    try:
        _, sets = load_suite(Path("evals/suite.json"))
    finally:
        os.chdir(cwd)
    assert sets and all(any(q["kind"] == "unknown" for q in qs["questions"]) for _, qs in sets)


def test_pin_number_above_the_package_pin_count_is_wrong():
    """A 16-pin package has no pin 20 (that's the 20-pin LCCC), even when the key lists 20 for other packages."""
    q = dict(PIN_Q, question="On the KT7210C, which pin number is RESET?", expect_pin="4",
             other_package_pins=["20"], package_pins=16)
    bad = "Datasheet facts:\n- RESET is pin 20 [kt7210.pdf p.3]\nNot verified:\n- Nothing"
    assert score(q, bad)["no_wrong_claims"] is False and score(q, bad)["correct_value"] is False
    assert score(dict(q, question="On the KT7210C in the D (SOIC) package, which pin number is RESET?"),
                 "Datasheet facts:\n- RESET is pin 4 [kt7210.pdf p.3]\nReasoning:\n- On the FK (LCCC) package RESET is pin 20."
                 )["no_wrong_claims"] is True
