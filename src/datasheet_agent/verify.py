"""Checks done by code, not by the model.

Small local models misread tables: in a flattened pin table they can take a
number from the wrong column, or from a list of no-connect pins, and still cite
the right page. So the agent

1. reads pin-function tables out of the page text itself (`find_pin_tables`),
   and gives them to the model as checked facts, and
2. checks each answer afterwards (`check_answer`): pin numbers against those
   tables, values such as "16 V" against the pages each sentence cites, and
   quoted text against the datasheet. Anything that doesn't match becomes a
   warning shown under the answer.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .library import Datasheet

# --- pin tables --------------------------------------------------------------

_PIN_PAGE = re.compile(r"pin\s+(functions|descriptions?|configuration|assignments?)", re.I)
_NAME = re.compile(r"^[A-Z][A-Z0-9_/+]{0,10}$")
_NUM = re.compile(r"^\d{1,3},?$")
_DASH = {"—", "–", "-", "--"}
# Not pin names, even though they look like one in a table row.
_NOT_NAMES = {"NC", "NO", "PIN", "TYPE", "NAME", "DESCRIPTION", "I", "O", "I/O"}


@dataclass(frozen=True)
class PinRow:
    name: str
    numbers: tuple[str | None, ...]  # one per package column; None where it has no pin
    description: str

    @property
    def all_numbers(self) -> set[int]:
        return {int(n) for n in self.numbers if n}


@dataclass
class PinTable:
    document: str
    page: int
    columns: list[str]
    rows: list[PinRow] = field(default_factory=list)

    def get(self, name: str) -> PinRow | None:
        name = name.upper()
        return next((r for r in self.rows if r.name == name), None)

    def describe(self, row: PinRow) -> str:
        """e.g. 'RESET: pin 4 (D, P, PS packages); pin 10 (FK package). Active low reset ...'"""
        parts = [
            f"pin {num} ({col} package{'s' if ',' in col else ''})"
            for num, col in zip(row.numbers, self.columns)
            if num
        ]
        text = f"{row.name}: " + "; ".join(parts)
        return f"{text}. {row.description}" if row.description else text + "."


def _header_columns(lines: list[str], ncols: int) -> list[str]:
    """Package names from the table header ('D (SOIC),' 'P (PDIP),' ... 'FK (LCCC)')."""
    start = next((i for i, l in enumerate(lines) if l.strip().upper() in ("NO.", "NO", "PIN NO.")), None)
    if start is None:
        return [f"column {i + 1}" for i in range(ncols)]
    groups: list[str] = []
    joining = False
    for line in lines[start + 1:]:
        line = line.strip()
        tokens = line.split()
        # Stop at the first table row ('CONT 5 12 ...') or a bare number.
        if not tokens or _NUM.match(tokens[0]) or (len(tokens) > 1 and _NUM.match(tokens[1])):
            break
        if joining and groups:
            groups[-1] += " " + line
        else:
            groups.append(line)
        joining = line.endswith(",")
    groups = [g.rstrip(",") for g in groups]
    return groups if len(groups) == ncols else [f"column {i + 1}" for i in range(ncols)]


def parse_pin_table(text: str, document: str = "", page: int = 0) -> PinTable | None:
    """Read a pin-function table from one page of extracted text, if it has one.

    Handles rows that start with the pin name followed by one number per
    package, like 'RESET 4 10 Input Active low reset input ...'.
    """
    if not _PIN_PAGE.search(text):
        return None
    lines = text.splitlines()
    candidates = []
    for line in lines:
        tokens = line.split()
        if len(tokens) < 2 or not _NAME.match(tokens[0]) or tokens[0] in _NOT_NAMES:
            continue
        nums = []
        for tok in tokens[1:]:
            if _NUM.match(tok) or tok in _DASH:
                nums.append(tok.rstrip(","))
            else:
                break
        digits = 0
        for tok in nums:  # count leading real numbers
            if tok in _DASH and digits == 0 and len(nums) > 1:
                digits += 1  # a package without this pin, e.g. 'NC — 1, 3, ...'
                continue
            if tok in _DASH:
                break
            digits += 1
        if any(n not in _DASH for n in nums):
            candidates.append((tokens, nums, digits))
    if len(candidates) < 3:
        return None
    # The number of package columns is the most common count of leading numbers.
    ncols = Counter(d for _, _, d in candidates if d).most_common(1)[0][0]

    table = PinTable(document, page, _header_columns(lines, ncols))
    for tokens, nums, _ in candidates:
        if len(nums) < ncols:
            continue
        cols = tuple(None if n in _DASH else n for n in nums[:ncols])
        if not any(cols):
            continue
        rest = tokens[1 + ncols:]
        if rest and rest[0] in _DASH:  # an empty 'type' column
            rest = rest[1:]
        if any(r.name == tokens[0] for r in table.rows):
            continue
        table.rows.append(PinRow(tokens[0], cols, " ".join(rest)))
    return table if len(table.rows) >= 3 else None


def find_pin_tables(sheets: list[Datasheet]) -> list[PinTable]:
    tables = []
    for sheet in sheets:
        for number, text in enumerate(sheet.pages, start=1):
            table = parse_pin_table(text, sheet.title, number)
            if table:
                tables.append(table)
    return tables


def mentioned_pins(question: str, tables: list[PinTable]) -> list[tuple[PinTable, PinRow]]:
    """The pins a question asks about; every pin if it asks about pins in general."""
    asks_pins = re.search(r"\bpin(s|out)?\b", question, re.I)
    found = []
    for table in tables:
        named = [r for r in table.rows if _name_pattern(r.name).search(question)]
        found += [(table, r) for r in (named or (table.rows if asks_pins else []))]
    return found


def pin_facts(question: str, tables: list[PinTable]) -> str:
    """Pin facts for the question, as text for the model or the user. '' if none apply."""
    hits = mentioned_pins(question, tables)
    if not hits:
        return ""
    by_table: dict[int, list[PinRow]] = {}
    for table, row in hits:
        by_table.setdefault(id(table), []).append(row)
    blocks = []
    for table in tables:
        rows = by_table.get(id(table))
        if rows:
            lines = "\n".join(table.describe(r) for r in rows)
            blocks.append(f"From the pin table on [{table.document} p.{table.page}]:\n{lines}")
    return "\n\n".join(blocks)


def _name_pattern(name: str) -> re.Pattern:
    # Short names (OUT, GND) only in capitals, so "out" in prose doesn't count.
    flags = re.I if len(name) >= 4 else 0
    return re.compile(rf"(?<![\w/]){re.escape(name)}(?![\w/])", flags)


# --- checking an answer --------------------------------------------------------

_LABEL = re.compile(r"\[\s*([^\[\]\n]*?\.pdf)\s*[,;:]?\s*(?:p|pp|pg|page|pages)\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*\]", re.I)
_UNITS = r"(mv|v|ma|µa|ua|na|a|kω|mω|ω|kohm|ohm|ohms|khz|mhz|hz|°c|mw|w|ns|µs|us|ms|pf|nf|µf|uf|%)"
_VALUE = re.compile(rf"(?<![\w.])(\d+(?:\.\d+)?)\s*{_UNITS}(?![a-zω])", re.I)
_QUOTE = re.compile(r"[\"“]([^\"”\n]{20,})[\"”]")


def _norm(text: str) -> str:
    """Lowercase, one space between words, no space between a number and its unit."""
    text = text.lower().replace("deg c", "°c").replace("ohms", "ω").replace("ohm", "ω")
    text = text.replace("μ", "µ").replace("−", "-").replace("–", "-")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"(\d)\s+(?=(mv|v|ma|µa|ua|na|a|kω|mω|ω|khz|mhz|hz|°c|mw|w|ns|µs|us|ms|pf|nf|µf|uf|%)\b)", r"\1", text)


def _value_on(value: str, unit: str, page_text: str) -> bool:
    unit = _norm(unit)
    return re.search(rf"(?<![\d.]){re.escape(value)}{re.escape(unit)}(?![a-zω])", page_text) is not None


@dataclass
class CheckResult:
    checks: int = 0
    warnings: list[str] = field(default_factory=list)


def check_answer(text: str, sheets: list[Datasheet], tables: list[PinTable]) -> CheckResult:
    """Check pin numbers, values and quotes in an answer against the datasheets."""
    result = CheckResult()
    pages = {(s.title.lower(), n): _norm(t) for s in sheets for n, t in enumerate(s.pages, start=1)}
    titles = {s.title.lower(): s.title for s in sheets}

    # 1. Pin numbers, against the pin tables.
    for table in tables:
        for row in table.rows:
            name = _name_pattern(row.name).pattern
            flags = re.I if len(row.name) >= 4 else 0
            claims = re.finditer(
                rf"{name}[^.\n,;]{{0,30}}?\b(?i:pins?)\s*(?i:no\.?\s*|number\s*|#)?(\d+)"
                rf"|\b(?i:pins?)\s*(?i:no\.?\s*|number\s*|#)?(\d+)\s*(?:\(|is|=|:|-|–)?\s*(?:the\s+)?{name}",
                text,
                flags,
            )
            for m in claims:
                claimed = int(m.group(1) or m.group(2))
                result.checks += 1
                if claimed not in row.all_numbers:
                    where = "; ".join(table.describe(row).split(": ", 1)[1].split(". ")[:1])
                    result.warnings.append(
                        f"The answer says {row.name} is pin {claimed}, but the pin table on "
                        f"{table.document} p.{table.page} gives {row.name} as {where}."
                    )

    # 2. Values (16 V, 200 mA, ...) in sentences that cite pages.
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        cited = [
            pages.get((m.group(1).strip().lower(), p))
            for m in _LABEL.finditer(sentence)
            for p in range(int(m.group(2)), int(m.group(3) or m.group(2)) + 1)
        ]
        cited = [c for c in cited if c is not None]
        if len(titles) == 1 and not cited:
            only = next(iter(titles))
            cited = [pages.get((only, int(m.group(1))))
                     for m in re.finditer(r"\[\s*(?:p|pp|page)\.?\s*(\d+)\s*\]", sentence, re.I)]
            cited = [c for c in cited if c is not None]
        if not cited:
            continue
        for m in _VALUE.finditer(_LABEL.sub("", sentence)):
            value, unit = m.group(1), m.group(2)
            result.checks += 1
            if not any(_value_on(value, unit, page) for page in cited):
                labels = ", ".join(f"p.{l.group(2)}" for l in _LABEL.finditer(sentence)) or "the cited page"
                result.warnings.append(f"{m.group(0).strip()} is not on {labels}, which the answer cites for it.")

    # 3. Quoted text must appear in the datasheet.
    everything = " ".join(pages.values())
    for m in _QUOTE.finditer(text):
        quote = _norm(m.group(1)).strip(" .,;:")
        result.checks += 1
        if quote not in everything:
            short = m.group(1) if len(m.group(1)) <= 70 else m.group(1)[:67] + "..."
            result.warnings.append(f'The quote "{short}" is not in the datasheet text.')

    # Each problem once, in order.
    result.warnings = list(dict.fromkeys(result.warnings))
    return result
