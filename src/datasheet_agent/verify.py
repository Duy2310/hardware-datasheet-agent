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
from .search import tokenize

# --- pin tables --------------------------------------------------------------

_PIN_PAGE = re.compile(r"pin\s+(functions|descriptions?|configuration|assignments?)", re.I)
_NAME = re.compile(r"^[A-Z][A-Z0-9_/+\u2212\u2013-]{0,10}$")  # IN1−, V−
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


def _one_line_header(lines: list[str], ncols: int) -> list[str] | None:
    """'NAME LCCC(1) SOIC, SOT23-8, VSSOP, CDIP, PDIP, SO, TSSOP, CFP(1)' (LM358, p.3):
    every package of a column but the last ends in a comma, and a column ends at the first
    word without one. Footnote marks like '(1)' are dropped."""
    for line in lines:
        tokens = line.split()
        if len(tokens) < 3 or tokens[0].upper() != "NAME":
            continue
        groups: list[list[str]] = [[]]
        for tok in tokens[1:]:
            groups[-1].append(re.sub(r"\(\d\)$", "", tok))
            if not tok.endswith(","):
                groups.append([])
        columns = [" ".join(g).rstrip(",") for g in groups if g]
        return columns if len(columns) == ncols else None
    return None


def _header_columns(lines: list[str], ncols: int) -> list[str]:
    """Package names from the table header ('D (SOIC),' 'P (PDIP),' ... 'FK (LCCC)')."""
    one_line = _one_line_header(lines, ncols)
    if one_line:
        return one_line
    start = next((i for i, l in enumerate(lines) if l.strip().upper() in ("NO.", "NO", "PIN NO.")), None)
    if start is None:  # SN74HC595 (p.3): a lone 'NAME' line, then the packages of each column
        start = next((i for i, l in enumerate(lines) if l.strip().upper() == "NAME"), None)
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
        joining = line.endswith(",") or tokens[-1].lower() == "or"  # 'SSOP, or' / 'TSSOP'
    groups = [re.sub(r",?\s+or\s+", ", ", g).rstrip(",") for g in groups]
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


def _column_names(column: str) -> list[str]:
    """Ways to name a package column: 'D (SOIC), FK (LCCC)' -> ['D', 'SOIC', 'FK', 'LCCC']."""
    names = []
    for part in column.split(","):
        m = re.match(r"\s*([A-Za-z0-9-]+)\s*(?:\(([^)]+)\))?", part)
        if m:
            names += [n for n in m.groups() if n]
    return names


def _names_package(text: str, name: str) -> bool:
    if len(name) == 1:  # 'D', 'P': only as 'D (SOIC)' or 'D package'
        return re.search(rf"(?<![\w/]){name}\s*(?:\(|package\b|-package\b)", text) is not None
    if len(name) == 2 and name.isalpha():  # 'FK', 'PW', 'SO': capitals only
        return re.search(rf"(?<![\w/]){name}(?![\w/])", text) is not None
    return re.search(rf"(?<![\w/]){re.escape(name)}(?![\w/])", text, re.I) is not None


def requested_columns(question: str, table: PinTable) -> list[int]:
    """The package columns the question names, e.g. 'in the FK (LCCC) package'."""
    return [i for i, col in enumerate(table.columns)
            if any(_names_package(question, n) for n in _column_names(col))]


_ASKED_PACKAGE = re.compile(r"\b(?:in|on|for)\s+the\s+([A-Z][A-Za-z0-9-]*(?:\s*\([^)]*\))?)\s+package\b")


def question_package(question: str) -> str | None:
    """The package a question names ('D (SOIC)' in 'on the LM358 in the D (SOIC) package'), if any."""
    m = _ASKED_PACKAGE.search(question)
    return m.group(1) if m else None


def package_unmatched(question: str, table: PinTable, row: PinRow) -> str | None:
    """The package the question names when the table cannot say which column is it
    and the columns disagree for this pin; None if the pin number is unambiguous.

    LM358 (evals/results/received, 2026-12-24 21:38): the header was not read, columns
    were 'column 1' (20-pin LCCC) and 'column 2' (8-pin), and a question about the D
    package got pin 20 for V+ and 17 for OUT2, which the pin check passed because
    those numbers are in the row."""
    package = question_package(question)
    if not package or requested_columns(question, table):
        return None
    return package if len({n for n in row.numbers if n}) > 1 else None


def _asked_packages(question: str, column: str) -> list[str]:
    """The packages of a column the question names: 'P (PDIP)' from the column
    'D (SOIC), P (PDIP), PS (SO)' for a question about the P (PDIP) package."""
    parts = [p.strip() for p in column.split(",") if p.strip()]
    named = [p for p in parts if any(_names_package(question, n) for n in _column_names(p))]
    return named or [column]


def _package_line(table: PinTable, row: PinRow, cols: list[int], question: str) -> str:
    """'RESET is pin 10 on the FK (LCCC) package. Input Active low ... [ne555.pdf p.3]'

    Only the package asked about: given every package of the column, or the other
    columns' numbers, llama3.2 copied the list ("pin 8 on the D (SOIC), P (PDIP),
    ... package is VCC", evals Q4 on c8096a3) or took another column's number
    ("pin 4 on the FK package", Q5 on 5f8dd5f). Verification still knows every column.

    The label goes once, at the end of the line, as the system prompt says. Right
    after the number ("pin 10 on the FK (LCCC) package [ne555.pdf p.3]") llama3.2
    took the page for the pin: "RESET is pin 3 on the FK (LCCC) package", Q5 on 6edd946.
    """
    facts = []
    for i in cols:
        num = row.numbers[i] if i < len(row.numbers) else None
        for package in _asked_packages(question, table.columns[i]):
            facts.append(f"{row.name} is pin {num} on the {package} package." if num
                         else f"{row.name} has no pin on the {package} package.")
    if row.description:
        facts.append(row.description.rstrip(".") + ".")
    return " ".join(facts) + f" [{table.document} p.{table.page}]"


def _unmatched_line(table: PinTable, row: PinRow, question: str) -> str:
    """Said instead of a list of numbers when the question's package matches no column:
    given 'pin 20 (column 1 package); pin 8 (column 2 package)' llama3.2 picked column 1."""
    package = package_unmatched(question, table, row)
    if not package:
        return ""
    return (f"{row.name}: the pin table on [{table.document} p.{table.page}] lists more than one "
            f"pin number, but it could not be matched to the {package} package, so the number "
            f"for that package is not known. Do not guess one.")


def pin_facts(question: str, tables: list[PinTable]) -> str:
    """Pin facts for the question, as text for the model or the user. '' if none apply.

    When the question names a package, each line starts with that package's pin
    number: a small model given 'pin 4 (D ... packages); pin 10 (FK package)' for an
    FK question answered with neither (evals/results/2026-12-19_015559...).
    """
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
            cols = requested_columns(question, table)
            lines = "\n".join(_package_line(table, r, cols, question) if cols
                              else _unmatched_line(table, r, question) or table.describe(r)
                              for r in rows)
            blocks.append(f"From the pin table on [{table.document} p.{table.page}]:\n{lines}")
    return "\n\n".join(blocks)


def without_asked_pin_rows(text: str, document: str, page: int, question: str,
                           tables: list[PinTable]) -> str:
    """Excerpt text for the model with the asked pins' table rows made number-free.

    The CHECKED FACTS give one number, for the asked package. The raw row beside it
    ('OUT1 2 1 O Output' on LM358 p.3) holds every package's number, and llama3.2
    answered from the row: LCCC pin 2 for the D package, OUT1 (2026-12-25 003944);
    SN74HC595 QB on PDIP and RCLK on SOIC the same (004028). So the row loses its
    numbers: 'OUT1 (pin number: see CHECKED FACTS) O Output'. Other rows stay.
    Verification still reads the full page text.
    """
    rows = {r.name: r for t, r in mentioned_pins(question, tables)
            if t.document == document and t.page == page}
    if not rows:
        return text
    lines = []
    for line in text.splitlines():
        tokens = line.split()
        row = rows.get(tokens[0]) if tokens else None
        if row:
            ncols = len(row.numbers)
            nums = [t.rstrip(",") for t in tokens[1:1 + ncols]]
            if len(nums) == ncols and all((n in _DASH) if want is None else n == want
                                          for n, want in zip(nums, row.numbers)):
                rest = " ".join(tokens[1 + ncols:])
                line = f"{row.name} (pin number: see CHECKED FACTS) {rest}".rstrip()
        lines.append(line)
    return "\n".join(lines)


_PIN_NUMBER = r"\b(?i:pins?)\s*(?i:no\.?\s*|number\s*|#)?(\d+)"
#: Between a pin number and the name in "pin 8 on the D (SOIC), P (PDIP) package is VCC".
PACKAGE_GAP = r"\s+(?i:on|in|for)\s+(?i:the\s+)?[^.\n;]{0,80}?\b(?i:packages?)\s+(?i:is|=|:)\s*(?i:the\s+)?"


def pin_claim_regex(name: str) -> re.Pattern:
    """'RESET is pin 4', 'pin 4 (RESET)', 'pin 4 on the D (SOIC) package is RESET',
    '4 is the pin number of RESET' (llama3.2, pin-reset-d on 643c905).
    Groups: n1..n4 the number; gap1..gap4 the text between name and number."""
    pat = _name_pattern(name).pattern
    flags = re.I if len(name) >= 4 else 0
    num = r"\b(?i:pins?)\s*(?i:no\.?\s*|number\s*|#)?(?P<n{0}>\d+)"
    return re.compile(
        rf"{pat}(?P<gap1>[^.\n,;]{{0,30}}?){num.format(1)}"
        rf"|{num.format(2)}(?P<gap2>\s*(?:\(|is|=|:|-|–)?\s*(?:the\s+)?){pat}"
        rf"|{num.format(3)}(?P<gap3>{PACKAGE_GAP}){pat}"
        rf"|(?<![\w.,])(?P<n4>\d+)(?P<gap4>\s+(?i:is)\s+(?i:the\s+)?(?i:pin\s+(?:number\s+)?(?:of|for)\s+(?:the\s+)?)){pat}",
        flags,
    )


_PACKAGE_MENTION = re.compile(
    r"(?<![\w/])([A-Z]{1,4})(?:\s*\([A-Z][A-Za-z0-9-]{2,}\))?\s+packages?\b"
    r"|(?<![\w/])([A-Z]{1,4})\s*\([A-Z][A-Za-z0-9-]{2,}\)")
_LIST_JOIN = re.compile(r"^[\s,/]*(?:(?:and|or)\s+)?(?:the\s+)?$")


def _package_groups(sentence: str, pin_names: set[str]) -> list[tuple[int, int]]:
    """Spans of package mentions, a list like 'D (SOIC), P (PDIP) package' as one."""
    spans = [m.span() for m in _PACKAGE_MENTION.finditer(sentence)
             if (m.group(1) or m.group(2)) not in pin_names]
    groups: list[list[int]] = []
    for start, end in spans:
        if groups and _LIST_JOIN.match(sentence[groups[-1][1]:start]):
            groups[-1][1] = end
        else:
            groups.append([start, end])
    return [(a, b) for a, b in groups]


def pin_claim_items(text: str, name: str, other_names: list[str] = ()) -> list[tuple[int, str]]:
    """(number, packages) for each claim about pin `name`; packages is the text of
    the package mentions the claim is about, '' if none. A claim of the form 'pin 8
    on the D (SOIC), P (PDIP) package is VCC' is about the packages it lists; any
    other package mention in the sentence belongs to the nearest claim, so in
    'RESET is pin 4, and on the FN package RESET is pin 10' FN goes with pin 10.
    Claims with another pin's name in between ('RESET to VCC (pin 8)') are about
    that other pin and are skipped."""
    others = [_name_pattern(n) for n in other_names if n != name]
    pin_names = {n.upper() for n in other_names} | {name.upper()}
    items = []
    sentences = [s for line in text.splitlines() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", line)]
    for sentence in sentences:
        found = []  # (number, span, own packages or None)
        for m in pin_claim_regex(name).finditer(sentence):
            gap = next(g for g in (m.group("gap1"), m.group("gap2"), m.group("gap3"), m.group("gap4"))
                       if g is not None)
            if any(o.search(gap) for o in others):
                continue
            number = int(m.group("n1") or m.group("n2") or m.group("n3") or m.group("n4"))
            found.append((number, m.span(), gap if m.group("gap3") is not None else None))
        if not found:
            continue
        packages = ["" for _ in found]
        for start, end in _package_groups(sentence, pin_names):
            free = [i for i, f in enumerate(found) if f[2] is None]
            if not free:
                break
            def distance(i):
                a, b = found[i][1]
                return max(start - b, a - end, 0)
            nearest = min(free, key=distance)
            packages[nearest] += " " + sentence[start:end]
        items += [(n, own if own is not None else packages[i].strip())
                  for i, (n, _, own) in enumerate(found)]
    return items


def columns_named(text: str, table: PinTable) -> list[int]:
    """Package columns a piece of text names."""
    return [i for i, col in enumerate(table.columns)
            if any(_names_package(text, n) for n in _column_names(col))]


_SIGNED = r"[+\-–−]?\d+(?:\.\d+)?"
_RANGE_UNITS = r"(?:mV|V|mA|µA|uA|A|°C|ºC|kHz|MHz|Hz)"
_TWO_IN_A_ROW = re.compile(rf"(?<![\w.±])({_SIGNED})\s+({_SIGNED})\s*({_RANGE_UNITS})(?![A-Za-z])")
_FROM_TO = re.compile(
    rf"(?<![\w.±])({_SIGNED})\s*{_RANGE_UNITS}?\s*(?:to|through|\.\.\.?|\s[–—-]\s|[–—])\s*({_SIGNED})\s*({_RANGE_UNITS})(?![A-Za-z])")
_MIN = re.compile(rf"\bmin(?:imum)?\.?\s*[:=]?\s*({_SIGNED})\s*({_RANGE_UNITS})?", re.I)
_MAX = re.compile(rf"\bmax(?:imum)?\.?\s*[:=]?\s*({_SIGNED})\s*({_RANGE_UNITS})?", re.I)


def _num(text: str) -> float:
    return float(text.replace("–", "-").replace("−", "-"))


def reversed_ranges(line: str) -> list[str]:
    """Ranges whose low end is above the high end: '16 V to 4.5 V', 'min 70 °C, max 0 °C'."""
    line = re.sub(r"\[[^\]]*\]", "", line)  # not page labels
    bad = []
    for m in list(_TWO_IN_A_ROW.finditer(line)) + list(_FROM_TO.finditer(line)):
        if _num(m.group(1)) > _num(m.group(2)):
            bad.append(m.group(0).strip())
    lows, highs = list(_MIN.finditer(line)), list(_MAX.finditer(line))
    if len(lows) == 1 and len(highs) == 1 and _num(lows[0].group(1)) > _num(highs[0].group(1)):
        bad.append(f"min {lows[0].group(1)}, max {highs[0].group(1)}")
    return bad


def _name_pattern(name: str) -> re.Pattern:
    # Short names (OUT, GND) only in capitals, so "out" in prose doesn't count.
    flags = re.I if len(name) >= 4 else 0
    return re.compile(rf"(?<![\w/]){re.escape(name)}(?![\w/])", flags)


# --- ratings tables (Absolute Maximum Ratings, Recommended Operating Conditions) --

_RATING_SECTION = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?(absolute maximum ratings|recommended operating conditions)\b", re.I
)
_SECTION_END = re.compile(r"^\d+(?:\.\d+)+\s+[A-Z]|^\(\d+\)\s")
_UNIT_TOKENS = {"V", "mV", "µV", "μV", "A", "mA", "µA", "μA", "nA", "°C", "W", "mW",
                "Hz", "kHz", "MHz", "Ω", "kΩ", "MΩ", "ns", "µs", "μs", "ms", "s", "pF", "nF", "µF", "μF"}
_NUMBER = re.compile(r"^[±+\-–−]?\d+(?:\.\d+)?$")
_SYMBOL = re.compile(r"^(V|I|T|P|R|C|f|t)[A-Za-z0-9()]{0,7}$")
_PART = re.compile(r"^[A-Z]{1,4}\d{2,5}[A-Z0-9-]*,?$")
_CUES = re.compile(
    r"\b(max(imum)?|min(imum)?|limits?|range|ratings?|recommended|absolute|operating|"
    r"highest|lowest|allowed|safe|how (high|low|much)|can i)\b", re.I)


@dataclass(frozen=True)
class Rating:
    kind: str  # "Absolute maximum rating" or "Recommended operating condition"
    parameter: str  # e.g. "VCC Supply voltage"
    variant: str | None  # e.g. "NA555, NE555, SA555", or None for all parts
    values: dict[str, str]  # column ("MIN", "MAX", ...) -> value
    unit: str
    document: str
    page: int

    def describe(self) -> str:
        name = f"{self.parameter}, {self.variant}" if self.variant else self.parameter
        values = ", ".join(f"{col.lower()} {val} {self.unit}".rstrip() for col, val in self.values.items())
        return f"{self.kind}: {name}: {values} [{self.document} p.{self.page}]"


def _clean(label: str) -> str:
    return re.sub(r"\(\d\)", "", label).strip(" ,")


def parse_ratings(text: str, document: str = "", page: int = 0) -> list[Rating]:
    """Read the Absolute Maximum Ratings and Recommended Operating Conditions tables.

    Rows come out of a PDF like 'VCC Supply voltage(2) 18 V', or split over lines:
    'VCC Supply voltage' / 'NA555, NE555, SA555 4.5 16' / 'V' / 'SE555 4.5 18'.
    """
    out: list[Rating] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = _RATING_SECTION.match(lines[i].strip())
        i += 1
        if not m:
            continue
        kind = "Absolute maximum rating" if m.group(1).lower().startswith("abs") else "Recommended operating condition"
        columns = ["MAX"] if kind.startswith("Abs") else ["MIN", "MAX"]
        param: str | None = None
        section: list[Rating] = []
        while i < len(lines):
            line = lines[i].strip()
            if _SECTION_END.match(line) or _RATING_SECTION.match(line):
                break
            i += 1
            tokens = line.split()
            if not tokens:
                continue
            if all(t in ("MIN", "NOM", "TYP", "MAX", "UNIT") for t in tokens):
                columns = [t for t in tokens if t != "UNIT"]
                continue
            if len(tokens) == 1 and tokens[0] in _UNIT_TOKENS:
                # A unit on its own line belongs to the rows just above it.
                section = [r if r.unit or r.parameter != param else
                           Rating(r.kind, r.parameter, r.variant, r.values, tokens[0], r.document, r.page)
                           for r in section]
                continue
            unit = tokens.pop() if tokens[-1] in _UNIT_TOKENS else ""
            nums: list[str] = []
            while tokens and (_NUMBER.match(tokens[-1]) or (tokens[-1] == "VCC" and unit)):
                nums.insert(0, tokens.pop().replace("–", "-").replace("−", "-"))
            label = _clean(" ".join(tokens))
            is_variant = bool(tokens) and all(_PART.match(t) for t in tokens)
            if not is_variant and label:
                param = label
            if not nums or not param:
                continue
            cols = columns[-len(nums):] if len(nums) <= len(columns) else columns
            if len(nums) == 1 and "MAX" in columns:
                cols = ["MAX"]
            values = dict(zip(cols, nums))
            section.append(Rating(kind, param, label if is_variant else None, values, unit, document, page))
        # Variants of one parameter share a unit when only one of them shows it.
        units = {r.parameter: r.unit for r in section if r.unit}
        out += [r if r.unit else Rating(r.kind, r.parameter, r.variant, r.values,
                                         units.get(r.parameter, ""), r.document, r.page)
                for r in section]
    # A real rating always has a unit; this drops page footers like '... MARCH 2026'.
    return [r for r in out if r.unit]


def find_ratings(sheets: list[Datasheet]) -> list[Rating]:
    return [r for s in sheets for n, t in enumerate(s.pages, start=1) for r in parse_ratings(t, s.title, n)]


def rating_facts(question: str, ratings: list[Rating]) -> str:
    """The ratings a question asks about, as text. '' if it isn't about limits."""
    if not _CUES.search(question):
        return ""
    asked = set(tokenize(question)) - {"max", "min", "rating", "voltage", "current", "temperature"}
    generic = set(tokenize(question)) & {"voltage", "current", "temperature"}
    picked = []
    for r in ratings:
        words = set(tokenize(r.parameter))
        if words & asked or (generic and words & generic and not asked & _ANY_PARAMETER_WORD):
            picked.append(r)
    # A question that names a part gets only the rows for that part (and rows for
    # every part). With all four TA rows (NA555, NE555, SA555, SE555) llama3.2
    # never copied the NE555 one: it rewrote it as "MIN 0 °C" / "MAX 70 °C" with
    # one label (ta-range in 2026-12-19_015559, 2026-12-20_233429,
    # 2026-12-21_000838). Pin facts already name only the asked package.
    named = {part for r in picked for part in _parts(r.variant)
             if re.search(rf"(?<![\w-]){re.escape(part)}(?![\w-])", question, re.I)}
    if named:
        picked = [r for r in picked if not r.variant or named & set(_parts(r.variant))]
    return "\n".join(dict.fromkeys(r.describe() for r in picked))


def _parts(variant: str | None) -> list[str]:
    """'NA555, NE555, SA555' -> ['NA555', 'NE555', 'SA555']."""
    return [p.strip() for p in (variant or "").split(",") if p.strip()]


# Words that name a specific parameter; if the question uses one, only matching rows count.
_ANY_PARAMETER_WORD = {"supply", "input", "output", "junction", "storage", "lead", "case",
                       "free", "air", "operating", "vcc", "vdd", "power", "dissipation"}


# --- checking an answer --------------------------------------------------------

_LABEL = re.compile(r"\[\s*([^\[\]\n]*?\.pdf)\s*[,;:]?\s*(?:p|pp|pg|page|pages)\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?(?:[\s,;(][^\[\]\n]*)?\]", re.I)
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
    """True if the page has the value with that unit. Tables often give a range
    with one unit, like '4.5 16v' (min, max), so up to three other numbers may
    stand between the value and its unit."""
    unit = _norm(unit)
    between = r"(?:\s+[±+\-]?\d+(?:\.\d+)?){0,3}\s*"
    pattern = rf"(?<![\d.]){re.escape(value)}{between}{re.escape(unit)}(?![a-zω])"
    return re.search(pattern, page_text) is not None


_HEADINGS = ("datasheet facts", "reasoning", "not verified")


def _section_lines(text: str, name: str) -> list[str]:
    """The lines under a heading like 'Datasheet facts:' up to the next heading."""
    lines, inside = [], False
    for line in text.splitlines():
        head = line.strip().strip("*#: ").lower()
        if head in _HEADINGS:
            inside = head == name
            continue
        if inside:
            lines.append(line)
    return lines


UNCITED_FACT = "Listed as a datasheet fact but no page is cited"
#: This many uncited lines under "Datasheet facts" means the model pasted excerpt text
#: instead of answering (pin-reset-d in evals/results/2026-12-20_225447: 48 lines of
#: raw page 3 text). One or two uncited lines are an ordinary slip, not a paste.
COPIED_EXCERPT_LINES = 5


def copied_excerpts(warnings: list[str]) -> bool:
    """True if the warnings show the answer pasted excerpts under "Datasheet facts"."""
    return sum(w.startswith(UNCITED_FACT) for w in warnings) >= COPIED_EXCERPT_LINES


@dataclass
class CheckResult:
    checks: int = 0
    warnings: list[str] = field(default_factory=list)
    # Not errors: numbers in the model's own reasoning that are not in the datasheet.
    notes: list[str] = field(default_factory=list)
    # Pin claims that matched the pin table (a subset of `checks`).
    pin_confirmed: int = 0


def _in_ratings(value: str, unit: str, ratings: list[Rating]) -> bool:
    """True if a parsed ratings row has the value with that unit. Tables often print
    one unit for several rows ('NA555 -40 105' / '°C' / 'NE555 0 70'), so in the page
    text a later row's value has no unit next to it; the ratings parser reads it right."""
    unit = _norm(unit)
    return any(
        _norm(r.unit) == unit and value in {v.lstrip("±+-–−") for v in r.values.values()}
        for r in ratings
    )


def _variant_set(variant: str) -> set[str]:
    return {v.strip().upper() for v in variant.split(",") if v.strip()}


def _variants_named(sentence: str, rows: list[Rating]) -> set[str]:
    """Part variants from the ratings tables that a sentence names, e.g. {'NE555'}."""
    known = {v for r in rows if r.variant for v in _variant_set(r.variant)}
    return {v for v in known if re.search(rf"(?<![\w]){re.escape(v)}(?![\w])", sentence, re.I)}


_BARE_FACT = re.compile(r"^[\s\-*•]*(\d+)\s*(?:\[[^\]]*\][\s.]*)?$")


def spell_out_bare_pins(text: str, pin_names: list[str], question: str) -> str:
    """A fact line that is only a number and a citation ("4 [ne555.pdf p.3]") answers
    the pin the question names, if it names exactly one: add "RESET is pin 4" for it
    so the pin check sees it. Without this the answer is never checked (0 checks)."""
    names = {n for n in pin_names if _name_pattern(n).search(question)}
    if len(names) != 1:
        return text
    name = next(iter(names))
    extra = [f"{name} is pin {m.group(1)}" for l in _section_lines(text, "datasheet facts")
             if (m := _BARE_FACT.match(l))]
    return text + "\n" + "\n".join(extra) if extra else text


def check_answer(
    text: str,
    sheets: list[Datasheet],
    tables: list[PinTable],
    ratings: list[Rating] | None = None,
    question: str = "",
) -> CheckResult:
    """Check pin numbers, values and quotes in an answer against the datasheets.

    With the question, a pin number from another package column than the one the
    question names is a warning too, unless its line names that other package."""
    result = CheckResult()
    pin_text = spell_out_bare_pins(text, [r.name for t in tables for r in t.rows], question) if question else text
    pages = {(s.title.lower(), n): _norm(t) for s in sheets for n, t in enumerate(s.pages, start=1)}
    titles = {s.title.lower(): s.title for s in sheets}

    # 1. Pin numbers, against the pin tables. A claim that names a package must
    #    give that package's number; one that names none must give the number of
    #    the package the question asks about, or of any package if it asks none.
    for table in tables:
        asked_cols = columns_named(question, table) if question else []
        for row in table.rows:
            for claimed, context in pin_claim_items(pin_text, row.name, [r.name for r in table.rows]):
                result.checks += 1
                named = columns_named(context, table)
                cols = named or asked_cols
                expected = {int(row.numbers[i]) for i in cols if i < len(row.numbers) and row.numbers[i]}
                if not cols:
                    expected = row.all_numbers
                if not cols and question and package_unmatched(question, table, row):
                    package = question_package(question)
                    result.warnings.append(
                        f"The answer says {row.name} is pin {claimed}, but the pin table on "
                        f"{table.document} p.{table.page} lists more than one number for {row.name} "
                        f"and could not be matched to the {package} package, so {claimed} is not confirmed."
                    )
                    continue
                if claimed in expected:
                    result.pin_confirmed += 1
                    continue
                if claimed not in row.all_numbers:
                    where = "; ".join(table.describe(row).split(": ", 1)[1].split(". ")[:1])
                    result.warnings.append(
                        f"The answer says {row.name} is pin {claimed}, but the pin table on "
                        f"{table.document} p.{table.page} gives {row.name} as {where}."
                    )
                    continue
                homes = [i for i, n in enumerate(row.numbers) if n and int(n) == claimed]
                where = " and ".join(table.columns[i] for i in homes)
                wanted = " and ".join(table.columns[i] for i in cols)
                why = "the answer names" if named else "the question asks about"
                result.warnings.append(
                    f"The answer says {row.name} is pin {claimed}, which is its number on the "
                    f"{where} package, not on the {wanted} package {why} "
                    f"(pin table on {table.document} p.{table.page})."
                )

    # 2. Values (16 V, 200 mA, ...) in sentences that cite pages.
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        keys = [
            (m.group(1).strip().lower(), p)
            for m in _LABEL.finditer(sentence)
            for p in range(int(m.group(2)), int(m.group(3) or m.group(2)) + 1)
        ]
        keys = [k for k in keys if k in pages]
        if len(titles) == 1 and not keys:
            only = next(iter(titles))
            keys = [(only, int(m.group(1)))
                    for m in re.finditer(r"\[\s*(?:p|pp|page)\.?\s*(\d+)\s*\]", sentence, re.I)]
            keys = [k for k in keys if k in pages]
        if not keys:
            continue
        cited = [pages[k] for k in keys]
        rows = [r for r in ratings or [] if (r.document.lower(), r.page) in keys]
        labels = ", ".join(f"p.{l.group(2)}" for l in _LABEL.finditer(sentence)) or "the cited page"
        named = _variants_named(sentence, rows)
        for m in _VALUE.finditer(_LABEL.sub("", sentence)):
            value, unit = m.group(1), m.group(2)
            result.checks += 1
            if not any(_value_on(value, unit, page) for page in cited) and not _in_ratings(value, unit, rows):
                result.warnings.append(f"{m.group(0).strip()} is not on {labels}, which the answer cites for it.")
                continue
            # A value from another part's row: 'NE555 ... 85 °C' is the SA555's limit.
            matches = [r for r in rows if _in_ratings(value, unit, [r])]
            if named and matches and not any(r.variant is None or named & _variant_set(r.variant)
                                             for r in matches):
                others = ", ".join(dict.fromkeys(r.variant for r in matches))
                result.warnings.append(
                    f"{m.group(0).strip()} is the {others} value on {labels}, not the "
                    f"{', '.join(sorted(named))} value the answer gives it for."
                )

    # 2b. Ranges whose low end is above the high end.
    for line in text.splitlines():
        for r in reversed_ranges(line):
            result.checks += 1
            result.warnings.append(f"Reversed range (the minimum is above the maximum): {r}")

    # 3. Quoted text must appear in the datasheet.
    everything = " ".join(pages.values())
    for m in _QUOTE.finditer(text):
        quote = _norm(m.group(1)).strip(" .,;:")
        result.checks += 1
        if quote not in everything:
            short = m.group(1) if len(m.group(1)) <= 70 else m.group(1)[:67] + "..."
            result.warnings.append(f'The quote "{short}" is not in the datasheet text.')

    # 4. The format: every line under "Datasheet facts" needs a page label, and
    #    the model's own reasoning doesn't belong there. Small models sometimes put
    #    a label on a line of its own and copy table header rows under it
    #    ('[ne555.pdf p.4]' / 'MIN MAX UNIT' / 'TA Operating free-air temperature').
    #    A line right after such a label (or after another header) counts as cited
    #    when it has no number and appears word for word on the labeled page, since
    #    it then claims nothing that could be wrong. Anything else still needs a label.
    header_pages: list[str] = []
    for line in _section_lines(text, "datasheet facts"):
        item = line.lstrip("-*• ").strip()
        if not item or item.lower().rstrip(".") in ("nothing", "none", "n/a"):
            header_pages = []
            continue
        short = item if len(item) <= 70 else item[:67] + "..."
        cited = _LABEL.search(item) or re.search(r"\[\s*(?:p|pp|page)\.?\s*\d+", item, re.I)
        if cited and not _LABEL.sub("", item).strip(" .,;:"):
            header_pages = [pages[(m.group(1).strip().lower(), p)]
                            for m in _LABEL.finditer(item)
                            for p in range(int(m.group(2)), int(m.group(3) or m.group(2)) + 1)
                            if (m.group(1).strip().lower(), p) in pages]
            continue
        if re.match(r"(likely|in general|probably|i think|it is recommended)\b", item, re.I):
            result.warnings.append(f'Reasoning was listed as a datasheet fact: "{short}"')
            header_pages = []
        elif cited:
            header_pages = []
        elif (header_pages and not re.search(r"\d", item)
              and any(f" {_norm(item)} " in f" {page} " for page in header_pages)):
            continue
        else:
            result.warnings.append(f'{UNCITED_FACT}: "{short}"')
            header_pages = []

    # 5. Numbers in the model's own reasoning ("Likely a 12 V supply is safe"). That is
    #    advice, often right, so these are notes and never warnings: they must not
    #    fail an answer or an eval. They tell the user which numbers the datasheet
    #    text does not back.
    for line in _section_lines(text, "reasoning"):
        for m in _VALUE.finditer(_LABEL.sub("", line)):
            value, unit = m.group(1), m.group(2)
            if not any(_value_on(value, unit, page) for page in pages.values()) \
                    and not _in_ratings(value, unit, ratings or []):
                result.notes.append(f"{m.group(0).strip()} (in the reasoning)")
    result.notes = list(dict.fromkeys(result.notes))

    # Each problem once, in order.
    result.warnings = list(dict.fromkeys(result.warnings))
    return result


#: Reasoning or "Not verified" text that doubts a pin number the pin table gives.
#: llama3.2 wrote these next to a correct, checked pin in every full run: "the
#: datasheet only confirms the pin number for the FK package, not the SE555"
#: (pin-reset-fk, evals/results/2026-12-20_225351 to 2026-12-22_003557) and
#: "the datasheet does not specify a pin number for RESET in the FK (LCCC) package"
#: (pin-reset-d, 2026-12-19_015559).
_PIN_DOUBT = re.compile(
    r"\b(does\s+not|doesn't|did\s+not)\s+(?:explicitly\s+)?(?:specify|provide|state|give|list|confirm)\b"
    r"|\bonly\s+confirms\b|\bnot\s+(?:explicitly\s+)?(?:specified|provided|stated|confirmed)\b"
    r"|\bnot\s+safe\s+to\s+assume\b|\bshould\s+not\s+assume\b"
    r"|\bindeed\s+has\b", re.I)
_PIN_WORDS = re.compile(r"\bpins?(?:out)?\b", re.I)


def drop_pin_doubts(text: str, result: CheckResult) -> str:
    """Remove sentences from "Reasoning" and "Not verified" that doubt a pin number
    the answer gave and the pin table confirmed. Only when every pin claim in the
    answer matched the table (no warnings, at least one match): then the doubt is
    the model contradicting a fact that code checked. Other sentences stay."""
    if result.pin_confirmed < 1 or result.warnings:
        return text
    out, section = [], ""
    for line in text.splitlines():
        head = line.strip().strip("*#: ").lower()
        if head in _HEADINGS:
            section = head
            out.append(line)
            continue
        if section in ("reasoning", "not verified") and _PIN_WORDS.search(line):
            bullet = re.match(r"\s*[-*•]?\s*", line).group(0)
            sentences = re.split(r"(?<=[.!?])\s+", line[len(bullet):])
            kept = [x for x in sentences if not (_PIN_WORDS.search(x) and _PIN_DOUBT.search(x))]
            if len(kept) != len(sentences):
                body = " ".join(kept).strip()
                # "Likely," alone is what is left of a line that was all doubt.
                if re.fullmatch(r"(?:likely|in general)[,:]?", body, re.I):
                    body = ""
                if not body:
                    continue
                line = bullet + body
        out.append(line)
    return "\n".join(out)
