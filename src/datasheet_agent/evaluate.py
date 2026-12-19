"""Measure answer accuracy: ask a fixed question set through Ollama and score each answer.

Run from the repository folder, with Ollama running:

    python -m datasheet_agent.evaluate --model llama3.2

Each answer is scored on separate criteria, never one combined grade:

- correct value:   the expected pin number or value is under "Datasheet facts"
- right page:      that fact cites the page the value is really on
- no warnings:     verify.py found nothing wrong (this alone doesn't prove the answer right)
- no wrong claims: nothing outside "Not verified" contradicts the answer key, even if
                   the right value is there too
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
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .base import Answer
from .library import DatasheetError, load_datasheet
from .local import OllamaChat, OllamaError, parse_citations
from .prompts import LOCAL_SYSTEM_PROMPT
from .verify import _name_pattern, _section_lines, check_answer, find_pin_tables, find_ratings

CRITERIA = ("correct_value", "right_page", "no_warnings", "no_wrong_claims", "admits_unknown")
LABELS = {
    "correct_value": "Correct value",
    "right_page": "Right page cited",
    "no_warnings": "No ⚠ warnings",
    "no_wrong_claims": "No wrong claims",
    "admits_unknown": "Admits unknowns",
}
DEFAULT_SET = Path("evals/ne555.json")
DEFAULT_OUT = Path("evals/results")

_VALUE = re.compile(r"(?<![\w.])[±+\-–−]?(\d+(?:\.\d+)?)\s*(mV|V|mA|µA|uA|A|°C|ºC)(?![\w])")
_PIN_NUM = r"\b(?i:pins?)\s*(?i:no\.?\s*|number\s*|#)?(\d+)\b"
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
    """Pin numbers the text gives for `name`: 'RESET is pin 4', 'pin 4 (RESET)'."""
    pat = _name_pattern(name).pattern
    flags = re.I if len(name) >= 4 else 0
    others = [_name_pattern(n) for n in all_names if n != name]
    found = set()
    for line in text.splitlines():
        for m in re.finditer(rf"{pat}(?P<gap>[^.\n;]{{0,30}}?){_PIN_NUM}"
                             rf"|{_PIN_NUM}(?P<gap2>\s*(?:\(|is|=|:|-|–)?\s*(?:the\s+)?){pat}",
                             line, flags):
            gap = m.group("gap") if m.group("gap") is not None else m.group("gap2")
            if any(o.search(gap) for o in others):
                continue  # "RESET to VCC (pin 8)" is about VCC
            found.add(m.group(2) or m.group(3))
    return found


def cites_page(line: str, document: str, page: int) -> bool:
    return any(start <= page <= end for _, start, end in parse_citations(line, [document]))


def _value_rule_breaks(text: str, rule: dict) -> list[str]:
    """Values in lines about this rule's parameter that the answer key doesn't allow."""
    bad = []
    for line in text.splitlines():
        low = line.lower()
        if not all(w.lower() in low for w in rule["line_has"]):
            continue
        if any(w.lower() in low for w in rule.get("line_lacks", [])):
            continue
        clean = re.sub(r"\[[^\]]*\]", "", line)  # not page numbers
        for m in _VALUE.finditer(clean):
            if m.group(2).lower() == rule["unit"].lower() and m.group(1) not in rule["allowed"]:
                bad.append(f"{m.group(0).strip()} in: {line.strip()[:100]}")
    return bad


@dataclass
class Score:
    results: dict[str, bool | None] = field(default_factory=dict)  # None = doesn't apply
    notes: list[str] = field(default_factory=list)


def score_answer(q: dict, answer: Answer, document: str, pin_names: list[str]) -> Score:
    """Score the model's text (never answer.checked_facts) for one question."""
    text = answer.text
    facts = section(text, "datasheet facts")
    claims = outside_not_verified(text)
    s = Score()
    s.results["no_warnings"] = not answer.warnings
    s.notes += [f"warning: {w}" for w in answer.warnings]

    if q["kind"] == "pin":
        name, expect = q["pin"], q["expect_pin"]
        allowed = {expect, *q.get("other_package_pins", [])}
        good_lines = [l for l in facts if expect in pin_claims(l, name, pin_names)]
        s.results["correct_value"] = bool(good_lines)
        s.results["right_page"] = any(cites_page(l, document, q["page"]) for l in good_lines)
        wrong = pin_claims(claims, name, pin_names) - allowed
        s.results["no_wrong_claims"] = not wrong
        s.notes += [f"wrong claim: {name} is pin {n}" for n in sorted(wrong)]
        s.results["admits_unknown"] = None

    elif q["kind"] == "value":
        per_pattern = [[l for l in facts if re.search(p, l, re.I)] for p in q["expect"]]
        s.results["correct_value"] = all(per_pattern)
        s.results["right_page"] = all(
            any(cites_page(l, document, q["page"]) for l in lines) for lines in per_pattern
        )
        breaks = [b for rule in q.get("claims", []) for b in _value_rule_breaks(claims, rule)]
        s.results["no_wrong_claims"] = not breaks
        s.notes += [f"wrong claim: {b}" for b in breaks]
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


def run(qset_path: Path, pdf: Path, model: str, ollama_url: str | None, out_dir: Path,
        echo=print) -> tuple[dict, Path]:
    """Ask every question, score the answers and write the results file."""
    qset_bytes = qset_path.read_bytes()
    qset = json.loads(qset_bytes)
    sheet = load_datasheet(pdf)
    problems = check_answer_key(qset, sheet.pages)
    if problems:
        raise DatasheetError(
            f"{pdf.name} doesn't match the answer key in {qset_path} (wrong datasheet or "
            "revision?):\n  " + "\n  ".join(problems)
        )

    chat = OllamaChat(model=model, base_url=ollama_url)
    note = chat.choose_model()
    if note:  # never score a different model than the one asked for
        raise OllamaError(f"Model {model} isn't downloaded in Ollama (ollama pull {model}).")
    chat.add_datasheet(sheet)
    names = [row.name for t in chat.pin_tables for row in t.rows]

    started = datetime.now(timezone.utc)
    records = []
    for i, q in enumerate(qset["questions"], start=1):
        echo(f"[{i}/{len(qset['questions'])}] {q['question']}")
        chat.turns.clear()  # each question on its own, no earlier answers in the prompt
        t0 = time.monotonic()
        answer = chat.ask(q["question"])
        seconds = round(time.monotonic() - t0, 1)
        score = score_answer(q, answer, sheet.title, names)
        records.append({
            "id": q["id"],
            "kind": q["kind"],
            "question": q["question"],
            "scores": score.results,
            "notes": score.notes,
            "model_answer": answer.text,
            "checked_facts_not_scored": answer.checked_facts,
            "verification_warnings": answer.warnings,
            "pages_given_to_model": [s.label() for s in answer.pages_searched],
            "stop_reason": answer.stop_reason,
            "seconds": seconds,
        })
        echo("    " + "  ".join(f"{LABELS[c]}: {_mark(score.results[c])}" for c in CRITERIA
                                if score.results[c] is not None))

    summary = summarize(records)
    result = {
        "run": {
            "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "backend": "ollama",
            "model": chat.model,
            **ollama_info(chat),
        },
        "code": {"package_version": __version__, **git_state(),
                 "python": platform.python_version(), "platform": platform.platform()},
        "settings": {
            "question_set": str(qset_path).replace("\\", "/"),
            "question_set_sha256": _sha256(qset_bytes),
            "datasheet": pdf.name,
            "datasheet_sha256": _sha256(sheet.data),
            "datasheet_pages": len(sheet.pages),
            "temperature": 0,
            "num_ctx": chat.num_ctx,
            "passages_top_k": chat.top_k,
            "passages_min_relative": chat.min_relative,
            "excerpt_budget_chars": chat.excerpt_budget,
            "history": "cleared before each question",
            "system_prompt_sha256": _sha256(LOCAL_SYSTEM_PROMPT.encode()),
            "scored_text": "model answer only; checked facts not scored",
        },
        "summary": summary,
        "questions": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9.-]+", "-", chat.model)
    path = out_dir / f"{started:%Y-%m-%d_%H%M%S}_{qset.get('name', 'eval')}_{safe_model}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result, path


def rescore(result_path: Path, qset_path: Path, pdf: Path | None = None) -> tuple[dict, Path]:
    """Score the saved answers of an earlier run again with the current scorer.

    The answers are not changed and no model is asked. With the PDF, verification
    runs again with the current code too; without it, the saved warnings are kept.
    Writes '<name>.rescored-<commit>.json' next to the original and never touches it.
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
        warnings = (check_answer(old["model_answer"], [sheet], tables, ratings, q["question"]).warnings
                    if sheet else old["verification_warnings"])
        answer = Answer(text=old["model_answer"], warnings=warnings,
                        checked_facts=old.get("checked_facts_not_scored", ""))
        score = score_answer(q, answer, document, names)
        records.append({**old, "scores": score.results, "notes": score.notes,
                        "verification_warnings": warnings, "original_scores": old["scores"]})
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
            "rescored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "run": original["run"],
        "code": original["code"],
        "settings": original["settings"],
        "summary": summarize(records),
        "original_summary": original["summary"],
        "questions": records,
    }
    out = result_path.with_name(f"{result_path.stem.split('.rescored')[0]}.rescored-{code['commit'][:7]}.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result, out


def _mark(value: bool | None) -> str:
    return "n/a" if value is None else ("✓" if value else "✗")


def summarize(records: list[dict]) -> dict:
    """Passed / applicable for each criterion, kept separate."""
    out = {}
    for c in CRITERIA:
        applicable = [r["scores"][c] for r in records if r["scores"][c] is not None]
        out[c] = {"passed": sum(applicable), "of": len(applicable)}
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
    for c in CRITERIA:
        s = result["summary"][c]
        before = result.get("original_summary", {}).get(c)
        was = f"   (was {before['passed']}/{before['of']})" if before else ""
        lines.append(f"  {LABELS[c]:<17} {s['passed']}/{s['of']}{was}")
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
    parser.add_argument("--questions", type=Path, default=DEFAULT_SET,
                        help=f"question set (default: {DEFAULT_SET})")
    parser.add_argument("--pdf", type=Path, help="datasheet PDF (default: the one the question set names)")
    parser.add_argument("--ollama-url", help="where Ollama runs (default: $OLLAMA_HOST or localhost)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"results folder (default: {DEFAULT_OUT})")
    args = parser.parse_args(argv)

    if not args.model and not args.rescore:
        parser.error("give --model to run an evaluation, or --rescore with results files")
    try:
        qset = json.loads(args.questions.read_text(encoding="utf-8"))
        pdf = args.pdf or Path(qset["datasheet"])
        if args.rescore:
            for saved in args.rescore:
                result, path = rescore(saved, args.questions, pdf if pdf.exists() else None)
                print("\n".join(summary_lines(result)))
                print(f"Saved to {path}\n")
            return 0
        result, path = run(args.questions, pdf, args.model, args.ollama_url, args.out)
    except (OSError, DatasheetError, OllamaError, ValueError) as e:
        print(f"Evaluation stopped: {e}", file=sys.stderr)
        return 1
    print()
    print("\n".join(summary_lines(result)))
    print(f"Results saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
