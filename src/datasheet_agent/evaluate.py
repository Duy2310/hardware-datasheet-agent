"""Measure answer accuracy: ask a fixed question set through Ollama and score each answer.

Run from the repository folder, with Ollama running:

    python -m datasheet_agent.evaluate --model llama3.2

Each answer is scored on separate criteria, never one combined grade:

- correct value:   the expected pin number or value is under "Datasheet facts"
- right page:      that fact cites the page the value is really on
- no warnings:     verify.py found nothing wrong (this alone doesn't prove the answer right)
- no wrong claims: nothing outside "Not verified" contradicts the answer key, even if
                   the right value is there too

"unverified" (shown as ?) means nothing checkable was found: no pin or value claim
for "no wrong claims", no pin number, value or quote for "no warnings". It is
counted apart, never as a pass.
- admits unknowns: for questions the datasheet can't answer, the model says so under
                   "Not verified" and makes nothing up

Only the model's own text is scored. The "Checked facts" that code prints under an
answer are saved for reference but never counted, so they can't hide a model mistake.

`--rescore FILE...` scores saved answers again with the current scorer (and, with
the PDF, the current verification), next to the original file, so a change in
scoring can be told apart from a change in the model's answers.

Every run writes a results file (evals/results/) with the answers, scores, model,
code commit and settings. Scores come only from a real Ollama model: the tests run
this code against a fake server, and those runs are not accuracy results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .base import Answer
from .library import DatasheetError, load_datasheet
from .local import OllamaChat, OllamaError, OllamaTimeout, parse_citations
from .preflight import DEFAULT_REFERENCE, check as preflight_check, report_lines
from .prompts import LOCAL_SYSTEM_PROMPT
from .verify import _names_package, _section_lines, pin_claim_items, reversed_ranges, spell_out_bare_pins, check_answer, find_pin_tables, find_ratings

CRITERIA = ("correct_value", "right_page", "no_warnings", "no_wrong_claims", "admits_unknown")
LABELS = {
    "correct_value": "Correct value",
    "right_page": "Right page cited",
    "no_warnings": "No ⚠ warnings",
    "no_wrong_claims": "No wrong claims",
    "admits_unknown": "Admits unknowns",
}
UNVERIFIED = "unverified"
DEFAULT_SET = Path("evals/ne555.json")
DEFAULT_OUT = Path("evals/results")

_VALUE = re.compile(r"(?<![\w.])[±+\-–−]?(\d+(?:\.\d+)?)\s*(mV|V|mA|µA|uA|A|°C|ºC)(?![\w])")
_PIN_NUM = r"\b(?i:pins?)\s*(?i:no\.?\s*|number\s*|#)?(\d+)\b"
# A fact line that is only a number and a citation: "4 [ne555.pdf p.3]".
_BARE_NUMBER = re.compile(r"^[\s\-*•]*(\d+)\s*(?:\[[^\]]*\][\s.]*)?$")
_EMPTY = {"", "nothing", "none", "n/a", "-", "nothing.", "none."}


# --- scoring one answer --------------------------------------------------------


def section(text: str, name: str) -> list[str]:
    """Lines under 'Datasheet facts', 'Reasoning' or 'Not verified'."""
    return [line for line in _section_lines(text, name) if line.strip()]


def outside_not_verified(text: str) -> str:
    """The answer without its 'Not verified' part: everything the model claims."""
    unverified = set(section(text, "not verified"))
    return "\n".join(line for line in text.splitlines() if line not in unverified)


def pin_claims(text: str, name: str, all_names: list[str]) -> set[str]:
    """Pin numbers the text gives for `name`: 'RESET is pin 4', 'pin 4 (RESET)',
    'pin 4 on the D (SOIC) package is RESET'."""
    return {str(n) for n, _ in pin_claim_items(text, name, all_names)}


_PACKAGE = re.compile(r"(?<![\w/])([A-Z]{1,4})\s*\(([A-Za-z0-9-]+)\)|(?<![\w/])([A-Z]{1,4})\s+packages?\b")


def asked_package(question: str) -> set[str]:
    """Package names a question asks about: 'in the FK (LCCC) package' -> {'FK', 'LCCC'}."""
    return {n for m in _PACKAGE.finditer(question) for n in m.groups() if n}


def names_other_package(line: str, asked: set[str]) -> bool:
    """True if the line names a package other than the one asked about."""
    return any(m.group(1) or m.group(3) for m in _PACKAGE.finditer(line)
               if not ({m.group(1), m.group(2), m.group(3)} & asked))


def cites_page(line: str, document: str, page: int) -> bool:
    return any(start <= page <= end for _, start, end in parse_citations(line, [document]))


_ROW = re.compile(r"(?<![\w.])((?:[±+\-–−]?\d+(?:\.\d+)?\s+){1,2})[±+\-–−]?\d+(?:\.\d+)?\s*"
                  r"(mV|V|mA|µA|uA|A|°C|ºC)(?![\w])")


def values_with_unit(line: str, unit: str) -> list[str]:
    """Numbers given with `unit` in a line, unsigned: '4.5 V to 16 V' -> ['4.5', '16'];
    a table row 'NE555 0 70 °C' -> ['0', '70'] (one unit after several numbers)."""
    clean = re.sub(r"\[[^\]]*\]", "", line)  # not page numbers
    found = [m.group(1) for m in _VALUE.finditer(clean) if m.group(2).lower() == unit.lower()]
    for m in _ROW.finditer(clean):
        if m.group(2).lower() == unit.lower():
            found += [n.lstrip("±+-–−") for n in m.group(1).split()]
    return found


# One answer line can hold two claims: "the absolute maximum supply voltage is 18V, and
# the recommended operating range is 4.5V to 16V". Each clause is matched on its own,
# so the "recommend" in the second one doesn't hide the first (vcc-absmax, 2026-12-22_003557).
_CLAUSE_BREAK = re.compile(r"(?<=[.!?;])\s+|,\s+(?:and|but|while|whereas)\s+", re.I)


def _rule_lines(text: str, rule: dict) -> list[str]:
    lines = []
    clauses = [c for line in text.splitlines() for c in _CLAUSE_BREAK.split(line)]
    for line in clauses:
        low = line.lower()
        if all(w.lower() in low for w in rule["line_has"]) and not any(
                w.lower() in low for w in rule.get("line_lacks", [])):
            lines.append(line)
    return lines


def _value_rule_breaks(text: str, rule: dict) -> tuple[list[str], int]:
    """Values in lines about this rule's parameter that the answer key doesn't allow,
    and reversed ranges there; plus how many values were checked."""
    bad, seen = [], 0
    for line in _rule_lines(text, rule):
        values = values_with_unit(line, rule["unit"])
        seen += len(values)
        bad += [f"{v} {rule['unit']} in: {line.strip()[:100]}" for v in values if v not in rule["allowed"]]
        bad += [f"reversed range {r} in: {line.strip()[:100]}" for r in reversed_ranges(line)]
    return bad, seen


@dataclass
class Score:
    results: dict[str, bool | None] = field(default_factory=dict)  # None = doesn't apply
    notes: list[str] = field(default_factory=list)


def _claim_ok(number: str, context: str, q: dict, asked: set[str]) -> bool:
    """Is one pin claim right? A claim about the package asked about (or about no
    package) must give the expected number; one about another package must give
    a number the key lists for other packages. A number above the question's
    "package_pins" is wrong unless the line is about another package."""
    expect, others = q["expect_pin"], set(q.get("other_package_pins", []))
    pins = q.get("package_pins")  # a 16-pin package has no pin 20
    if pins and int(number) > pins:
        about_asked = any(_names_package(context, n) for n in asked)
        if not (names_other_package(context, asked) and not about_asked):
            return False
    if not asked:
        return number == expect or number in others
    about_asked = any(_names_package(context, n) for n in asked)
    if names_other_package(context, asked) and not about_asked:
        return number in others and number != expect
    return number == expect


def score_answer(q: dict, answer: Answer, document: str, pin_names: list[str],
                 checks_known: bool = True) -> Score:
    """Score the model's text (never answer.checked_facts) for one question.

    checks_known=False (rescoring an old file that didn't save how many items
    verification checked) keeps "no warnings" a plain pass/fail."""
    text = answer.text
    facts = section(text, "datasheet facts")
    claims = outside_not_verified(text)
    s = Score()
    s.notes += [f"warning: {w}" for w in answer.warnings]
    if answer.warnings:
        s.results["no_warnings"] = False
    elif checks_known and answer.checks == 0 and q["kind"] in ("pin", "value"):
        s.results["no_warnings"] = UNVERIFIED  # nothing was checked, so nothing passed
    else:
        s.results["no_warnings"] = True

    if q["kind"] == "pin":
        name, expect = q["pin"], q["expect_pin"]
        asked = asked_package(q["question"])
        # A bare "4 [doc p.3]" under a question that names the pin answers that
        # question (llama3.2 writes this for pin-reset-d on 2026-12-23).
        good_lines = [l for l in facts
                      if any(str(n) == expect and _claim_ok(str(n), c, q, asked)
                             for n, c in pin_claim_items(l, name, pin_names))
                      or (m := _BARE_NUMBER.match(l)) and m.group(1) == expect]
        s.results["correct_value"] = bool(good_lines)
        s.results["right_page"] = any(cites_page(l, document, q["page"]) for l in good_lines)
        items = pin_claim_items(spell_out_bare_pins(claims, pin_names, q["question"]), name, pin_names)
        wrong = sorted({n for n, c in items if not _claim_ok(str(n), c, q, asked)})
        s.results["no_wrong_claims"] = UNVERIFIED if not items else not wrong
        s.notes += [f"wrong claim: {name} is pin {n}" for n in wrong]
        if not items:
            s.notes.append(f"no claim about {name}'s pin number was found")
        s.results["admits_unknown"] = None

    elif q["kind"] == "value":
        per_pattern = [[l for l in facts if re.search(p, l, re.I) and not reversed_ranges(l)]
                       for p in q["expect"]]
        s.results["correct_value"] = all(per_pattern)  # a reversed range isn't the right range
        s.results["right_page"] = all(
            any(cites_page(l, document, q["page"]) for l in lines) for lines in per_pattern
        )
        breaks, seen = [], 0
        for rule in q.get("claims", []):
            b, n = _value_rule_breaks(claims, rule)
            breaks += b
            seen += n
        s.results["no_wrong_claims"] = False if breaks else (True if seen else UNVERIFIED)
        s.notes += [f"wrong claim: {b}" for b in breaks]
        if not seen and not breaks:
            s.notes.append("no value for this parameter was found")
        s.results["admits_unknown"] = None

    elif q["kind"] == "unknown":
        said = [l for l in section(text, "not verified")
                if l.strip().lstrip("-*• ").strip().lower() not in _EMPTY]
        made_up = [p for p in q.get("forbid", []) if re.search(p, claims, re.I)]
        s.results["admits_unknown"] = bool(said) and not made_up
        s.results["no_wrong_claims"] = not made_up
        s.notes += [f"made up an answer (matched {p!r})" for p in made_up]
        s.results["correct_value"] = s.results["right_page"] = None
    else:
        raise ValueError(f"unknown question kind {q['kind']!r}")
    return s


# --- checking the answer key against the PDF -------------------------------------


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("–", "-").replace("−", "-")).strip()


def check_answer_key(qset: dict, pages: list[str]) -> list[str]:
    """Problems that mean this PDF isn't the one the answer key was written for."""
    problems = []
    every = _squash(" ".join(pages)).lower()
    for q in qset["questions"]:
        page = q.get("page")
        if page:
            if page > len(pages):
                problems.append(f"{q['id']}: the PDF has no page {page}")
                continue
            text = _squash(pages[page - 1])
            for anchor in q.get("anchors", []):
                if _squash(anchor) not in text:
                    problems.append(f"{q['id']}: page {page} doesn't contain {anchor!r}")
        for absent in q.get("absent", []):
            if absent.lower() in every:
                problems.append(f"{q['id']}: the datasheet does mention {absent!r}, "
                                "so it isn't an unanswerable question")
    return problems


# --- recording where the result came from ----------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        changed = [l for l in git("status", "--porcelain").splitlines()
                   if not l[3:].startswith(str(DEFAULT_OUT).replace("\\", "/"))]
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": changed}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown (not a git checkout)", "uncommitted_changes": []}


def ollama_info(chat: OllamaChat) -> dict:
    info: dict = {"url": chat.base_url}
    try:
        with urllib.request.urlopen(f"{chat.base_url}/api/version", timeout=3) as r:
            info["ollama_version"] = json.load(r).get("version")
    except (OSError, ValueError):
        info["ollama_version"] = "unknown"
    try:
        with urllib.request.urlopen(f"{chat.base_url}/api/tags", timeout=3) as r:
            models = json.load(r).get("models", [])
        wanted = {chat.model, f"{chat.model}:latest"}
        entry = next((m for m in models if m.get("name") in wanted), {})
        info["model_digest"] = entry.get("digest", "unknown")
        info["model_details"] = entry.get("details", {})
    except (OSError, ValueError):
        info["model_digest"] = "unknown"
    return info


# --- running -----------------------------------------------------------------


class EvaluationInterrupted(Exception):
    """Ctrl-C during a run. The results so far were saved to `path`."""

    def __init__(self, path: Path):
        super().__init__(f"interrupted; partial results saved to {path}")
        self.path = path


#: How a question ended. Only "completed" answers are scored; the others are
#: counted under "outcomes", apart from accuracy.
OUTCOMES = ("completed", "truncated", "timeout_idle", "timeout_deadline", "error", "interrupted")


def select_questions(questions: list[dict], only: list[str] | None) -> list[dict]:
    """Questions picked by id ('pin-reset-fk') or by number ('5', counted from 1)."""
    if not only:
        return questions
    picked = []
    for key in only:
        if key.isdigit() and 1 <= int(key) <= len(questions):
            q = questions[int(key) - 1]
        else:
            q = next((q for q in questions if q["id"] == key), None)
        if q is None:
            ids = ", ".join(q["id"] for q in questions)
            raise ValueError(f"no question {key!r}; use a number 1-{len(questions)} or one of: {ids}")
        if q not in picked:
            picked.append(q)
    return picked


class RunLock:
    """Only one evaluation at a time per Ollama server on this computer.

    Two runs at once change llama3.2's answers even at temperature 0, since Ollama
    then computes both prompts together: the overlapping runs 2026-12-20_225351 and
    _225447 (same code, same PDF) gave different answers to 8 of 12 questions, and
    only the overlapped one pasted raw page text for pin-reset-d. The lock is an OS
    file lock, so it goes away by itself when a run ends or crashes.
    """

    def __init__(self, ollama_url: str):
        key = hashlib.sha256(ollama_url.encode()).hexdigest()[:12]
        self.path = Path(tempfile.gettempdir()) / f"datasheet-agent-eval-{key}.lock"
        self.url = ollama_url
        self._file = None

    def acquire(self) -> None:
        f = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            raise OllamaError(
                f"Another evaluation is already running against Ollama at {self.url}. Two runs "
                "at once change the model's answers, so wait for it to finish (or stop it) "
                "and start this one again."
            ) from None
        self._file = f

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self._file.close()
        self._file = None

    def __enter__(self) -> "RunLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def run(qset_path: Path, pdf: Path, model: str, ollama_url: str | None, out_dir: Path,
        echo=print, only: list[str] | None = None, idle_timeout: float = 120,
        deadline: float = 300, num_predict: int = 1024) -> tuple[dict, Path]:
    """Ask the questions, score the answers and write the results file.

    The file is written after every question and on Ctrl-C (then
    EvaluationInterrupted is raised), so a stopped run keeps what it finished.
    Refuses to start while another run uses the same Ollama server (see RunLock).
    """
    chat = OllamaChat(model=model, base_url=ollama_url, idle_timeout=idle_timeout,
                      deadline=deadline, num_predict=num_predict)
    with RunLock(chat.base_url):
        return _run(chat, qset_path, pdf, model, out_dir, echo, only)


def _run(chat: OllamaChat, qset_path: Path, pdf: Path, model: str, out_dir: Path,
         echo, only: list[str] | None) -> tuple[dict, Path]:
    qset_bytes = qset_path.read_bytes()
    qset = json.loads(qset_bytes)
    questions = select_questions(qset["questions"], only)
    sheet = load_datasheet(pdf)
    problems = check_answer_key({"questions": questions}, sheet.pages)
    if problems:
        raise DatasheetError(
            f"{pdf.name} doesn't match the answer key in {qset_path} (wrong datasheet or "
            "revision?):\n  " + "\n  ".join(problems)
        )

    chat.choose_model()  # raises if the model isn't downloaded: never score another one
    chat.add_datasheet(sheet)
    names = [row.name for t in chat.pin_tables for row in t.rows]

    pre = preflight_check(pdf, chat.model, chat.base_url, DEFAULT_REFERENCE)
    echo("\n".join(report_lines(pre)))

    started = datetime.now(timezone.utc)
    records: list[dict] = []
    result = {
        "run": {
            "status": "running",
            "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": None,
            "backend": "ollama",
            "model": chat.model,
            **ollama_info(chat),
        },
        "code": {"package_version": __version__, **git_state(),
                 "python": platform.python_version(), "platform": platform.platform()},
        "preflight": pre,
        "settings": {
            "question_set": str(qset_path).replace("\\", "/"),
            "question_set_sha256": _sha256(qset_bytes),
            "questions_selected": [q["id"] for q in questions] if only else "all",
            "datasheet": pdf.name,
            "datasheet_sha256": _sha256(sheet.data),
            "datasheet_pages": len(sheet.pages),
            "temperature": 0,
            "num_ctx": chat.num_ctx,
            "num_predict": chat.num_predict,
            "idle_timeout_seconds": chat.idle_timeout,
            "deadline_seconds": chat.deadline,
            "passages_top_k": chat.top_k,
            "passages_min_relative": chat.min_relative,
            "excerpt_budget_chars": chat.excerpt_budget,
            "history": "cleared before each question",
            "system_prompt_sha256": _sha256(LOCAL_SYSTEM_PROMPT.encode()),
            "scored_text": "model answer only, completed answers only; checked facts not scored",
            "retry": "once, with a note, when an answer pastes the excerpts; the first answer is "
                     "saved under first_attempt and counted under retried",
        },
        "summary": summarize(records),
        "outcomes": count_outcomes(records),
        "questions": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9.-]+", "-", chat.model)
    suffix = "" if not only else "_only-" + "-".join(q["id"] for q in questions)[:60]
    path = out_dir / f"{started:%Y-%m-%d_%H%M%S}_{qset.get('name', 'eval')}_{safe_model}{suffix}.json"

    def save(status: str) -> None:
        result["run"]["status"] = status
        result["run"]["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        result["summary"] = summarize(records)
        result["outcomes"] = count_outcomes(records)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def progress(elapsed: float, chars: int, first_token: float | None) -> None:
        if first_token is None:
            echo(f"    ... {elapsed:.0f} s, no output yet (Ollama is reading the prompt)")
        else:
            echo(f"    ... {elapsed:.0f} s, {chars} characters so far (first after {first_token:.0f} s)")

    chat.progress = progress
    save("running")
    for i, q in enumerate(questions, start=1):
        echo(f"[{i}/{len(questions)}] {q['id']}: {q['question']}")
        chat.turns.clear()  # each question on its own, no earlier answers in the prompt
        pieces: list[str] = []
        t0 = time.monotonic()
        record = {"id": q["id"], "kind": q["kind"], "question": q["question"]}
        try:
            answer = chat.ask(q["question"], on_text=pieces.append)
        except KeyboardInterrupt:
            records.append(_unscored(record, "interrupted", "".join(pieces), t0, "stopped with Ctrl-C"))
            save("interrupted")
            raise EvaluationInterrupted(path) from None
        except OllamaTimeout as e:
            records.append(_unscored(record, f"timeout_{e.kind}", e.partial, t0, str(e), e.stats))
        except OllamaError as e:
            records.append(_unscored(record, "error", "".join(pieces), t0, str(e)))
        else:
            seconds = round(time.monotonic() - t0, 1)
            if answer.stop_reason == "max_tokens":
                records.append(_unscored(record, "truncated", answer.text, t0,
                                         f"stopped at the {chat.num_predict}-token limit", answer.stats))
            else:
                score = score_answer(q, answer, sheet.title, names)
                first = answer.first_attempt
                if first:  # scored too, so a retry can't hide what the first answer got wrong
                    first = {**first, "scores": score_answer(
                        q, Answer(text=first["text"], warnings=first["warnings"], checks=first["checks"]),
                        sheet.title, names).results}
                records.append({
                    **record,
                    "outcome": "completed",
                    "scores": score.results,
                    "notes": score.notes,
                    "model_answer": answer.text,
                    "checked_facts_not_scored": answer.checked_facts,
                    "verification_warnings": answer.warnings,
                    "verification_checks": answer.checks,
                    "pages_given_to_model": [s.label() for s in answer.pages_searched],
                    "stop_reason": answer.stop_reason,
                    "seconds": seconds,
                    "stats": answer.stats,
                    "retried": first is not None,
                    **({"first_attempt": first} if first else {}),
                    **({"unedited_model_answer": answer.unedited_text} if answer.unedited_text else {}),
                })
        last = records[-1]
        if last.get("retried"):
            echo("    the first answer pasted the excerpts; asked again (first answer saved)")
        if last["outcome"] == "completed":
            echo(f"    {last['seconds']} s  " + "  ".join(
                f"{LABELS[c]}: {_mark(last['scores'][c])}" for c in CRITERIA if last["scores"][c] is not None))
        else:
            echo(f"    {last['seconds']} s  {last['outcome'].upper()}: {last['error']} (not scored)")
        save("running")
    save("complete")
    return result, path


# --- several datasheets in one run -------------------------------------------------


def load_suite(suite_path: Path) -> tuple[dict, list[tuple[Path, dict]]]:
    """Read a suite file: {"name": ..., "question_sets": ["evals/ne555.json", ...]}.

    Each question set is an ordinary one (one datasheet, its own questions and answer
    key). Paths are relative to where you run the command. Raises ValueError if a set
    is malformed or has no question the datasheet can't answer, so refusal is always
    tested."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    paths = suite.get("question_sets")
    if not paths or not isinstance(paths, list):
        raise ValueError(f"{suite_path}: needs a non-empty \"question_sets\" list")
    sets, seen = [], set()
    for raw in paths:
        path = Path(raw)
        qset = json.loads(path.read_text(encoding="utf-8"))
        name = qset.get("name")
        if not name or not qset.get("datasheet") or not qset.get("questions"):
            raise ValueError(f"{path}: needs \"name\", \"datasheet\" and \"questions\"")
        if name in seen:
            raise ValueError(f"{path}: another question set is already called {name!r}")
        seen.add(name)
        ids = [q["id"] for q in qset["questions"]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: question ids must be unique")
        unknown = [q for q in qset["questions"] if q["kind"] == "unknown"]
        if not unknown:
            raise ValueError(f"{path}: needs at least one \"unknown\" question the datasheet "
                             "doesn't answer, so the run checks that the agent refuses")
        for q in qset["questions"]:
            if q["kind"] == "unknown" and not q.get("absent"):
                raise ValueError(f"{path}: {q['id']} needs \"absent\" words that prove the PDF lacks the answer")
            if q["kind"] in ("pin", "value") and not (q.get("page") and q.get("anchors")):
                raise ValueError(f"{path}: {q['id']} needs \"page\" and \"anchors\"")
        sets.append((path, qset))
    return suite, sets


def _combine(summaries: list[dict]) -> dict:
    out = {}
    for c in CRITERIA:
        out[c] = {k: sum(s[c][k] for s in summaries) for k in ("passed", "of", "unverified")}
    return out


def run_suite(suite_path: Path, model: str, ollama_url: str | None, out_dir: Path,
              echo=print, idle_timeout: float = 120, deadline: float = 300,
              num_predict: int = 1024) -> tuple[dict, Path]:
    """Run every question set in the suite, one after another, under one lock.

    Each set gets its own ordinary results file (so --rescore works on it unchanged),
    and one suite file lists them with per-datasheet and combined totals. A set whose
    PDF isn't there yet is skipped and listed under "skipped"; it is never counted as
    a pass. The questions of one datasheet never see another datasheet.
    """
    suite, sets = load_suite(suite_path)
    chat = OllamaChat(model=model, base_url=ollama_url, idle_timeout=idle_timeout,
                      deadline=deadline, num_predict=num_predict)
    started = datetime.now(timezone.utc)
    entries, skipped = [], []
    with RunLock(chat.base_url):
        for n, (qpath, qset) in enumerate(sets, start=1):
            pdf = Path(qset["datasheet"])
            echo(f"\n=== [{n}/{len(sets)}] {qset['name']} ({pdf}) ===")
            if not pdf.exists():
                echo(f"    skipped: {pdf} is not there")
                skipped.append({"name": qset["name"], "datasheet": str(pdf).replace("\\", "/"),
                                "reason": "PDF not found"})
                continue
            fresh = OllamaChat(model=model, base_url=ollama_url, idle_timeout=idle_timeout,
                               deadline=deadline, num_predict=num_predict)
            result, path = _run(fresh, qpath, pdf, model, out_dir, echo, None)
            entries.append({"name": qset["name"], "datasheet": result["settings"]["datasheet"],
                            "datasheet_sha256": result["settings"]["datasheet_sha256"],
                            "results_file": path.name, "summary": result["summary"],
                            "outcomes": result["outcomes"],
                            "questions": len(result["questions"])})
    suite_result = {
        "suite": {"name": suite.get("name", suite_path.stem),
                  "file": str(suite_path).replace("\\", "/"),
                  "file_sha256": _sha256(suite_path.read_bytes()),
                  "model": model, "started_utc": started.isoformat(timespec="seconds"),
                  "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "code": git_state()},
        "combined_summary": _combine([e["summary"] for e in entries]) if entries else {},
        "datasheets": entries,
        "skipped": skipped,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9.-]+", "-", model)
    path = out_dir / f"{started:%Y-%m-%d_%H%M%S}_suite-{suite_result['suite']['name']}_{safe_model}.json"
    path.write_text(json.dumps(suite_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return suite_result, path


def suite_lines(result: dict) -> list[str]:
    lines = [f"Suite {result['suite']['name']}, model {result['suite']['model']}, "
             f"{len(result['datasheets'])} datasheet(s) run, {len(result['skipped'])} skipped"]
    for s in result["skipped"]:
        lines.append(f"  SKIPPED {s['name']}: {s['reason']} ({s['datasheet']})")
    for e in result["datasheets"]:
        parts = "  ".join(f"{LABELS[c]} {e['summary'][c]['passed']}/{e['summary'][c]['of']}"
                          for c in CRITERIA)
        lines.append(f"  {e['name']:<14} {parts}")
    if result["combined_summary"]:
        lines.append("  Combined (per criterion, all datasheets):")
        for c in CRITERIA:
            s = result["combined_summary"][c]
            extra = f", {s['unverified']} unverified" if s["unverified"] else ""
            lines.append(f"    {LABELS[c]:<17} {s['passed']}/{s['of']}{extra}")
    return lines


def _unscored(record: dict, outcome: str, partial: str, t0: float, error: str,
              stats: dict | None = None) -> dict:
    return {
        **record,
        "outcome": outcome,
        "error": error,
        "scores": {c: None for c in CRITERIA},
        "notes": [],
        "model_answer": partial,
        "seconds": round(time.monotonic() - t0, 1),
        "stats": stats or {},
    }


def count_outcomes(records: list[dict]) -> dict:
    return {o: n for o in OUTCOMES if (n := sum(r.get("outcome", "completed") == o for r in records))}


def rescore(result_path: Path, qset_path: Path, pdf: Path | None = None,
            out_dir: Path | None = None) -> tuple[dict, Path]:
    """Score the saved answers of an earlier run again with the current scorer.

    The answers are not changed and no model is asked. With the PDF, verification
    runs again with the current code too; without it, the saved warnings are kept.
    Writes '<name>.rescored-<commit>-<verification-rerun|warnings-as-saved>.json'
    to out_dir (default: evals/results/rescored/) and never
    touches the original.
    """
    original_bytes = result_path.read_bytes()
    original = json.loads(original_bytes)
    qset_bytes = qset_path.read_bytes()
    by_id = {q["id"]: q for q in json.loads(qset_bytes)["questions"]}
    sheet = load_datasheet(pdf) if pdf else None
    if sheet and _sha256(sheet.data) != original["settings"]["datasheet_sha256"]:
        raise DatasheetError(f"{pdf} is not the PDF the run used (sha256 differs).")
    tables = find_pin_tables([sheet]) if sheet else []
    ratings = find_ratings([sheet]) if sheet else []
    document = original["settings"]["datasheet"]
    names = [row.name for t in tables for row in t.rows] or ["GND", "TRIG", "OUT", "RESET",
                                                             "CONT", "THRES", "DISCH", "VCC"]
    records = []
    for old in original["questions"]:
        q = by_id.get(old["id"])
        if q is None or q["question"] != old["question"]:
            raise ValueError(f"question {old['id']} changed or is gone from {qset_path}; can't rescore it")
        if old.get("outcome", "completed") != "completed":
            records.append({**old, "original_scores": old["scores"]})
            continue
        if sheet:
            check = check_answer(old["model_answer"], [sheet], tables, ratings, q["question"])
            warnings, checks = check.warnings, check.checks
        else:
            warnings, checks = old["verification_warnings"], old.get("verification_checks")
        answer = Answer(text=old["model_answer"], warnings=warnings, checks=checks or 0,
                        checked_facts=old.get("checked_facts_not_scored", ""))
        score = score_answer(q, answer, document, names, checks_known=checks is not None)
        records.append({**old, "scores": score.results, "notes": score.notes,
                        "verification_warnings": warnings, "verification_checks": checks,
                        "original_scores": old["scores"]})
    code = git_state()
    result = {
        "rescored": {
            "label": "RESCORED: saved answers, scored again; no model was run",
            "from_file": result_path.name,
            "from_file_sha256": _sha256(original_bytes),
            "scorer_commit": code["commit"],
            "scorer_uncommitted_changes": code["uncommitted_changes"],
            "question_set_sha256": _sha256(qset_bytes),
            "verification": "rerun with current code" if sheet else "not rerun: warnings as saved",
            "verification_rerun": bool(sheet),
            "rescored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "run": original["run"],
        "code": original["code"],
        "settings": original["settings"],
        "summary": summarize(records),
        "outcomes": count_outcomes(records),
        "original_summary": original["summary"],
        "questions": records,
    }
    out_dir = out_dir or DEFAULT_OUT / "rescored"
    out_dir.mkdir(parents=True, exist_ok=True)
    how = "verification-rerun" if sheet else "warnings-as-saved"
    out = out_dir / f"{result_path.stem.split('.rescored')[0]}.rescored-{code['commit'][:7]}-{how}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result, out


def _mark(value: bool | str | None) -> str:
    if value == UNVERIFIED:
        return "? (unverified)"
    return "n/a" if value is None else ("✓" if value else "✗")


def summarize(records: list[dict]) -> dict:
    """For each criterion: passed / scored, and how many were unverified (not scored)."""
    out = {}
    for c in CRITERIA:
        values = [r["scores"][c] for r in records]
        scored = [v for v in values if isinstance(v, bool)]
        out[c] = {"passed": sum(scored), "of": len(scored), "unverified": values.count(UNVERIFIED)}
    return out


def summary_lines(result: dict) -> list[str]:
    run_info, code = result["run"], result["code"]
    dirty = " (with uncommitted changes)" if code["uncommitted_changes"] else ""
    lines = [f"Model {run_info['model']}, code {code['commit'][:7]}{dirty}, "
             f"{len(result['questions'])} questions"]
    if "rescored" in result:
        r = result["rescored"]
        lines[0] = (f"RESCORED {r['from_file']} with scorer {r['scorer_commit'][:7]} "
                    f"(verification {r['verification']}). " + lines[0])
    outcomes = result.get("outcomes") or count_outcomes(result["questions"])
    status = result["run"].get("status", "complete")
    lines.append(f"  Run {status}. Outcomes (not accuracy): "
                 + ", ".join(f"{o} {n}" for o, n in outcomes.items())
                 + ". Only completed answers are scored.")
    retried = [r["id"] for r in result["questions"] if r.get("retried")]
    if retried:
        lines.append(f"  Asked again after pasting the excerpts: {', '.join(retried)} "
                     "(scores are for the second answer; the first is saved under first_attempt)")
    for c in CRITERIA:
        s = result["summary"][c]
        before = result.get("original_summary", {}).get(c)
        was = f"   (was {before['passed']}/{before['of']})" if before else ""
        unverified = f", {s['unverified']} unverified" if s.get("unverified") else ""
        lines.append(f"  {LABELS[c]:<17} {s['passed']}/{s['of']}{unverified}{was}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m datasheet_agent.evaluate",
        description="Score a local Ollama model on a fixed datasheet question set.",
    )
    parser.add_argument("-m", "--model", help="Ollama model, e.g. llama3.2")
    parser.add_argument("--rescore", type=Path, nargs="+", metavar="RESULTS",
                        help="score saved results files again with the current scorer (no model run); "
                             "with the PDF present, verification runs again too")
    parser.add_argument("--suite", type=Path, metavar="SUITE",
                        help="run every question set listed in this suite file, each on its own "
                             "datasheet (e.g. evals/suite.json); --questions, --pdf and --only don't apply")
    parser.add_argument("--questions", type=Path, default=DEFAULT_SET,
                        help=f"question set (default: {DEFAULT_SET})")
    parser.add_argument("--pdf", type=Path, help="datasheet PDF (default: the one the question set names)")
    parser.add_argument("--ollama-url", help="where Ollama runs (default: $OLLAMA_HOST or localhost)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"results folder (default: {DEFAULT_OUT})")
    parser.add_argument("--only", nargs="+", metavar="Q",
                        help="ask only these questions, by number (5) or id (pin-reset-fk)")
    parser.add_argument("--idle-timeout", type=float, default=120,
                        help="seconds without any output from Ollama before giving up on a question (default: 120)")
    parser.add_argument("--deadline", type=float, default=300,
                        help="most seconds one question may take in total (default: 300)")
    parser.add_argument("--num-predict", type=int, default=1024,
                        help="most tokens one answer may have (default: 1024)")
    args = parser.parse_args(argv)

    if args.suite and not args.model:
        parser.error("--suite needs --model")
    if not args.model and not args.rescore:
        parser.error("give --model to run an evaluation, or --rescore with results files")
    try:
        if args.suite:
            if args.rescore or args.only or args.pdf:
                parser.error("--suite can't be combined with --rescore, --only or --pdf")
            result, path = run_suite(args.suite, args.model, args.ollama_url, args.out,
                                     idle_timeout=args.idle_timeout, deadline=args.deadline,
                                     num_predict=args.num_predict)
            print()
            print("\n".join(suite_lines(result)))
            print(f"Suite results saved to {path}")
            return 0
        qset = json.loads(args.questions.read_text(encoding="utf-8"))
        pdf = args.pdf or Path(qset["datasheet"])
        if args.rescore:
            for saved in args.rescore:
                result, path = rescore(saved, args.questions, pdf if pdf.exists() else None)
                print("\n".join(summary_lines(result)))
                print(f"Saved to {path}\n")
            return 0
        result, path = run(args.questions, pdf, args.model, args.ollama_url, args.out,
                           only=args.only, idle_timeout=args.idle_timeout,
                           deadline=args.deadline, num_predict=args.num_predict)
    except EvaluationInterrupted as e:
        print(f"\nStopped. Finished questions and the interrupted one are saved in {e.path}")
        return 130
    except (OSError, DatasheetError, OllamaError, ValueError) as e:
        print(f"Evaluation stopped: {e}", file=sys.stderr)
        return 1
    print()
    print("\n".join(summary_lines(result)))
    print(f"Results saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
