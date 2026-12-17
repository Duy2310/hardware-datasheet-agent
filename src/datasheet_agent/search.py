"""Find the datasheet passages that best match a question (BM25 keyword search).

Free and offline: no model, no embeddings. Datasheets are dense with exact terms
(pin names, symbols such as VCC or tPD, part numbers), which keyword search
handles well.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .library import Datasheet

CHUNK_CHARS = 700

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in is it its
    me my of on or should so than that the their then there these this to was what
    when where which while who why will with would you your""".split()
)


# Datasheets mix full words and abbreviations; search treats them as one word.
_SYNONYMS = {
    "maximum": "max", "minimum": "min", "typical": "typ",
    "voltages": "voltage", "currents": "current", "pins": "pin",
    "capacitors": "capacitor", "resistors": "resistor", "ratings": "rating",
    "temp": "temperature",
}


def tokenize(text: str) -> list[str]:
    return [
        _SYNONYMS.get(t, t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS
    ]


@dataclass(frozen=True)
class Passage:
    document: str
    page: int  # 1-based
    text: str

    def label(self) -> str:
        return f"{self.document} p.{self.page}"


def split_page(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Split a page into pieces of about `limit` characters, on line breaks."""
    chunks, current = [], ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        while len(line) > limit:  # one very long line (some PDFs have no breaks)
            chunks.append(line[:limit])
            line = line[limit:]
        if current and len(current) + len(line) + 1 > limit:
            chunks.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def passages_of(sheets: list[Datasheet]) -> list[Passage]:
    return [
        Passage(sheet.title, number, chunk)
        for sheet in sheets
        for number, text in enumerate(sheet.pages, start=1)
        for chunk in split_page(text)
    ]


class PassageIndex:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(p.text)) for p in passages]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(passages)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, i: int, terms: dict[str, float]) -> float:
        tf, total = self._tf[i], 0.0
        norm = 1 - self.b + self.b * self._len[i] / (self._avg or 1)
        for t, weight in terms.items():
            f = tf.get(t)
            if f:
                total += weight * self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * norm)
        return total

    def search(
        self,
        query: str | list[tuple[str, float]],
        top_k: int = 6,
        budget_chars: int | None = None,
        min_relative: float = 0.25,
    ) -> list[Passage]:
        """The best passages for `query`, best first.

        `query` is a string, or (text, weight) pairs to weigh parts differently.
        Passages scoring under `min_relative` times the best score are dropped,
        and the total stays within `budget_chars`.
        """
        terms = query_terms(query)
        scored = [(sc, i) for i in range(len(self.passages)) if (sc := self.score(i, terms)) > 0]
        if not scored:
            return []
        scored.sort(key=lambda s: (-s[0], s[1]))
        cutoff = scored[0][0] * min_relative

        picked: list[Passage] = []
        used = 0
        for sc, i in scored:
            if sc < cutoff:
                break
            p = self.passages[i]
            if budget_chars is not None and used + len(p.text) > budget_chars and picked:
                continue
            picked.append(p)
            used += len(p.text)
            if len(picked) >= top_k:
                break
        return picked


def query_terms(query: str | list[tuple[str, float]]) -> dict[str, float]:
    parts = [(query, 1.0)] if isinstance(query, str) else query
    terms: dict[str, float] = {}
    for text, weight in parts:
        for t in tokenize(text):
            terms[t] = max(terms.get(t, 0.0), weight)
    return terms


def matching_lines(
    passage: Passage,
    query: str | list[tuple[str, float]],
    max_chars: int = 600,
    idf: dict[str, float] | None = None,
) -> str:
    """The lines of a passage that match the query best, in page order.

    Each picked line keeps the line after it, since datasheet values often
    continue on the next line. With `idf`, rare words count for more.
    """
    terms = query_terms(query)
    if idf:
        terms = {t: w * idf.get(t, 0.0) for t, w in terms.items()}
    lines = passage.text.splitlines()
    scored = []
    for i, line in enumerate(lines):
        tokens = set(tokenize(line))
        sc = sum(w for t, w in terms.items() if t in tokens)
        if sc:
            scored.append((sc, i))
    if not scored:
        return passage.text[:max_chars]
    scored.sort(key=lambda s: (-s[0], s[1]))
    keep: set[int] = set()
    used = 0
    for _, i in scored:
        for j in (i, i + 1):
            if j < len(lines) and j not in keep and used + len(lines[j]) <= max_chars:
                keep.add(j)
                used += len(lines[j]) + 1
        if used >= max_chars:
            break
    out, prev = [], None
    for j in sorted(keep):
        if prev is not None and j != prev + 1:
            out.append("...")
        out.append(lines[j])
        prev = j
    return "\n".join(out)
