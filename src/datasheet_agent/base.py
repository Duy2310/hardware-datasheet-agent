"""What every backend shares: the answer and source types, and the datasheet list."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .library import Datasheet, DatasheetError


@dataclass(frozen=True)
class Source:
    number: int
    document: str
    start_page: int
    end_page: int  # inclusive

    def label(self) -> str:
        if self.end_page <= self.start_page:
            return f"{self.document}, p. {self.start_page}"
        return f"{self.document}, pp. {self.start_page}-{self.end_page}"


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    stop_reason: str | None = None
    refusal_category: str | None = None
    served_by: str | None = None
    # Local backends: the pages the model was shown, so the user can check them.
    pages_searched: list[Source] = field(default_factory=list)
    # Local backends: how many pin numbers, values and quotes in the answer were
    # checked against the datasheet, and what didn't match (see verify.py).
    checks: int = 0
    warnings: list[str] = field(default_factory=list)
    # Local backends: numbers in the model's reasoning that the datasheet text doesn't
    # contain. Advice, not errors, so they never count as warnings.
    unbacked_numbers: list[str] = field(default_factory=list)
    # Local backends: the pin numbers and ratings code read from the datasheet
    # tables for this question, shown under the answer whatever the model wrote.
    checked_facts: str = ""
    # Ollama: timing and token counts for the answer (seconds_to_first_token,
    # prompt_tokens, output_tokens, ...), to tell slow prompt reading from long output.
    stats: dict = field(default_factory=dict)
    # Ollama: the first answer, when it pasted excerpts instead of answering and the
    # question was asked again ({"text": ..., "warnings": [...]}); None otherwise.
    first_attempt: dict | None = None
    #: What the model wrote, when `text` had doubts about a checked pin number removed.
    unedited_text: str | None = None


class SourceIndex:
    """Numbers cited pages, so the same pages always get the same number."""

    def __init__(self) -> None:
        self._by_key: dict[tuple[str, int, int], Source] = {}

    def add(self, document: str, start_page: int, end_page: int | None = None) -> Source:
        end = max(start_page, end_page if end_page is not None else start_page)
        key = (document, start_page, end)
        if key not in self._by_key:
            self._by_key[key] = Source(len(self._by_key) + 1, document, start_page, end)
        return self._by_key[key]

    @property
    def sources(self) -> list[Source]:
        return sorted(self._by_key.values(), key=lambda s: s.number)


TextCallback = Callable[[str], None]
CiteCallback = Callable[[list[Source]], None]


class BaseChat:
    """A conversation about a set of datasheets. Backends implement ask()."""

    #: Shown in the CLI banner.
    backend_name = "base"
    #: The most PDF bytes the backend can take in total, or None for no limit.
    max_total_bytes: int | None = None

    def __init__(self, model: str) -> None:
        self.model = model
        self.datasheets: list[Datasheet] = []

    @property
    def total_pdf_bytes(self) -> int:
        return sum(d.size for d in self.datasheets)

    def add_datasheet(self, sheet: Datasheet) -> None:
        if any(d.path == sheet.path for d in self.datasheets):
            raise DatasheetError(f"{sheet.title} is already loaded")
        limit = self.max_total_bytes
        if limit is not None and self.total_pdf_bytes + sheet.size > limit:
            raise DatasheetError(
                f"Can't add {sheet.title}: the loaded datasheets would total "
                f"{(self.total_pdf_bytes + sheet.size) / 1e6:.1f} MB, over the "
                f"{limit / 1e6:.0f} MB this backend can send. "
                "Start a new chat with fewer datasheets."
            )
        self.datasheets.append(sheet)

    def new(self) -> "BaseChat":
        """A fresh chat with the same settings."""
        raise NotImplementedError

    def ask(
        self,
        question: str,
        on_text: TextCallback = lambda s: None,
        on_cite: CiteCallback = lambda s: None,
    ) -> Answer:
        raise NotImplementedError

    def _require_datasheets(self) -> None:
        if not self.datasheets:
            raise DatasheetError("Load at least one datasheet first (/load <file.pdf>)")
