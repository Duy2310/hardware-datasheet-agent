"""The Claude backend: sends the PDFs themselves to Claude through the Messages API.

Optional: it needs a paid Claude API account. The mock and Ollama backends are free.
"""

from __future__ import annotations

from .base import Answer, BaseChat, CiteCallback, SourceIndex, TextCallback
from .library import Datasheet
from .prompts import SYSTEM_PROMPT

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# The Messages API caps a request at 32 MB. Base64 grows a file by 4/3, and the
# conversation text needs room too, so keep the raw PDFs well under that.
MAX_TOTAL_PDF_BYTES = 22 * 1024 * 1024


class ClaudeChat(BaseChat):
    """Keeps the conversation and the datasheets it has been given.

    The history is append-only: each datasheet is sent once, in the user turn
    after it was loaded, and every assistant turn goes back unchanged. That keeps
    the prompt cache warm and the model's earlier reasoning valid.
    """

    backend_name = "Claude API"
    max_total_bytes = MAX_TOTAL_PDF_BYTES

    def __init__(
        self,
        client=None,
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        max_tokens: int = 64000,
    ) -> None:
        if effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {', '.join(EFFORT_LEVELS)}")
        super().__init__(model)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.effort = effort
        self.max_tokens = max_tokens
        self.messages: list[dict] = []
        self._pending: list[Datasheet] = []

    def describe(self) -> str:
        return f"{self.backend_name}, model {self.model}, effort {self.effort}"

    def new(self) -> "ClaudeChat":
        return ClaudeChat(self.client, self.model, self.effort, self.max_tokens)

    def add_datasheet(self, sheet: Datasheet) -> None:
        super().add_datasheet(sheet)
        self._pending.append(sheet)

    def ask(
        self,
        question: str,
        on_text: TextCallback = lambda s: None,
        on_cite: CiteCallback = lambda s: None,
    ) -> Answer:
        """Send one question; stream the answer through the callbacks.

        on_text gets each piece of answer text as it arrives. on_cite gets the
        sources a passage cites, after that passage ends.
        """
        self._require_datasheets()

        attached = list(self._pending)
        content = [d.to_document_block() for d in attached]
        content.append({"type": "text", "text": question})
        self.messages.append({"role": "user", "content": content})
        self._pending.clear()

        index = SourceIndex()
        block_sources = []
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
                        src = _source_from_citation(index, event.citation)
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


def _source_from_citation(index: SourceIndex, citation):
    if getattr(citation, "type", None) != "page_location":
        return None
    title = citation.document_title or f"document {citation.document_index + 1}"
    # The API's end_page_number is exclusive.
    return index.add(title, citation.start_page_number, citation.end_page_number - 1)
