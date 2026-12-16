"""One chat about a set of datasheets, sent to Claude through the Messages API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import anthropic

from .library import MAX_TOTAL_PDF_BYTES, Datasheet, DatasheetError
from .prompts import SYSTEM_PROMPT

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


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


class SourceIndex:
    """Numbers the pages an answer cites, so the same pages get the same number."""

    def __init__(self) -> None:
        self._by_key: dict[tuple[str, int, int], Source] = {}

    def add(self, citation) -> Source | None:
        if getattr(citation, "type", None) != "page_location":
            return None
        title = citation.document_title or f"document {citation.document_index + 1}"
        start = citation.start_page_number
        # The API's end_page_number is exclusive.
        end = max(start, citation.end_page_number - 1)
        key = (title, start, end)
        if key not in self._by_key:
            self._by_key[key] = Source(len(self._by_key) + 1, title, start, end)
        return self._by_key[key]

    @property
    def sources(self) -> list[Source]:
        return sorted(self._by_key.values(), key=lambda s: s.number)


class DatasheetChat:
    """Keeps the conversation and the datasheets it has been given.

    The history is append-only: each datasheet is sent once, in the user turn
    after it was loaded, and every assistant turn goes back unchanged. That keeps
    the prompt cache warm and the model's earlier reasoning valid.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        max_tokens: int = 64000,
    ) -> None:
        if effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {', '.join(EFFORT_LEVELS)}")
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.messages: list[dict] = []
        self.datasheets: list[Datasheet] = []
        self._pending: list[Datasheet] = []

    # --- datasheets -------------------------------------------------------

    @property
    def total_pdf_bytes(self) -> int:
        return sum(d.size for d in self.datasheets)

    def add_datasheet(self, sheet: Datasheet) -> None:
        if any(d.path == sheet.path for d in self.datasheets):
            raise DatasheetError(f"{sheet.title} is already loaded")
        if self.total_pdf_bytes + sheet.size > MAX_TOTAL_PDF_BYTES:
            raise DatasheetError(
                f"Can't add {sheet.title}: the loaded datasheets would total "
                f"{(self.total_pdf_bytes + sheet.size) / 1e6:.1f} MB, over the "
                f"{MAX_TOTAL_PDF_BYTES / 1e6:.0f} MB a request can carry. "
                "Start a new chat with fewer datasheets."
            )
        self.datasheets.append(sheet)
        self._pending.append(sheet)

    # --- asking -----------------------------------------------------------

    def ask(
        self,
        question: str,
        on_text: Callable[[str], None] = lambda s: None,
        on_cite: Callable[[list[Source]], None] = lambda s: None,
    ) -> Answer:
        """Send one question; stream the answer through the callbacks.

        on_text gets each piece of answer text as it arrives. on_cite gets the
        sources a passage cites, after that passage ends.
        """
        if not self.datasheets:
            raise DatasheetError("Load at least one datasheet first (/load <file.pdf>)")

        attached = list(self._pending)
        content = [d.to_document_block() for d in attached]
        content.append({"type": "text", "text": question})
        self.messages.append({"role": "user", "content": content})
        self._pending.clear()

        index = SourceIndex()
        block_sources: list[Source] = []
        try:
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=self.messages,
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            ) as stream:
                for event in stream:
                    if event.type == "text":
                        on_text(event.text)
                    elif event.type == "citation":
                        src = index.add(event.citation)
                        if src and src not in block_sources:
                            block_sources.append(src)
                    elif event.type == "content_block_stop" and block_sources:
                        on_cite(block_sources)
                        block_sources = []
                final = stream.get_final_message()
        except BaseException:
            # Nothing came back: take the question off and keep the datasheets
            # queued, so the next question sends them.
            self.messages.pop()
            self._pending[:0] = attached
            raise

        text = "".join(b.text for b in final.content if b.type == "text")
        answer = Answer(text=text, sources=index.sources, stop_reason=final.stop_reason)
        if final.model != self.model:
            answer.served_by = final.model

        if final.stop_reason == "refusal":
            details = getattr(final, "stop_details", None)
            answer.refusal_category = getattr(details, "category", None)
            if not final.content:
                self.messages.pop()
                self._pending[:0] = attached
                return answer

        # Send the whole content back next turn (thinking blocks included).
        self.messages.append({"role": "assistant", "content": final.content})
        return answer
