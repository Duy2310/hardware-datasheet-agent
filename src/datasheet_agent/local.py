"""Free backends that need no API key.

- MockChat: no model at all. Searches the datasheets and shows the best passages.
- OllamaChat: a free open model running on your own PC through Ollama
  (https://ollama.com). It sees the best passages as text and answers from them.

Both read the PDFs' text locally (pypdf), so scanned PDFs without a text layer
won't work with them.
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .base import Answer, BaseChat, CiteCallback, SourceIndex, TextCallback
from .library import Datasheet, DatasheetError
from .prompts import LOCAL_SYSTEM_PROMPT
from .search import HEADING, Passage, PassageIndex, matching_lines, passages_of
from .verify import (
    PinTable,
    Rating,
    check_answer,
    copied_excerpts,
    drop_pin_doubts,
    find_pin_tables,
    find_ratings,
    mentioned_pins,
    pin_facts,
    rating_facts,
    without_asked_pin_rows,
)

DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class LocalChat(BaseChat):
    """Shared by the local backends: page text, search and turn history."""

    #: How much datasheet text one question may bring in.
    excerpt_budget = 9000
    top_k = 6
    #: Drop passages scoring below this fraction of the best one.
    min_relative = 0.1

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self._index: PassageIndex | None = None
        self._pin_tables: list[PinTable] | None = None
        self._ratings: list[Rating] | None = None
        self.turns: list[tuple[str, str]] = []  # (question, answer)

    def add_datasheet(self, sheet: Datasheet) -> None:
        if not sheet.has_text:
            raise DatasheetError(
                f"{sheet.title} has no text layer (probably a scanned PDF). The free "
                "backends need text; try a different copy of the datasheet."
            )
        super().add_datasheet(sheet)
        self._index = None
        self._pin_tables = None
        self._ratings = None

    @property
    def pin_tables(self) -> list[PinTable]:
        """Pin-function tables read from the datasheets by code (see verify.py)."""
        if self._pin_tables is None:
            self._pin_tables = find_pin_tables(self.datasheets)
        return self._pin_tables

    @property
    def ratings(self) -> list[Rating]:
        """Absolute maximum and recommended operating values, read by code."""
        if self._ratings is None:
            self._ratings = find_ratings(self.datasheets)
        return self._ratings

    def checked_facts(self, question: str) -> str:
        """Pin numbers and ratings that apply to the question, read by code."""
        parts = [pin_facts(question, self.pin_tables), rating_facts(question, self.ratings)]
        return "\n\n".join(p for p in parts if p)

    @property
    def index(self) -> PassageIndex:
        if self._index is None:
            self._index = PassageIndex(passages_of(self.datasheets))
        return self._index

    def search_query(self, question: str) -> list[tuple[str, float]]:
        # Include the previous question at a lower weight, so follow-ups like
        # "and pin 5?" still find the part being discussed.
        query = [(question, 1.0)]
        if self.turns:
            query.append((self.turns[-1][0], 0.3))
        return query

    def find_passages(self, question: str) -> list[Passage]:
        found = self.index.search(
            self.search_query(question),
            top_k=self.top_k,
            budget_chars=self.excerpt_budget,
            min_relative=self.min_relative,
        )
        if not found:
            # Nothing matched: fall back to the start of each datasheet (the summary).
            found = [p for p in self.index.passages if p.page == 1][: len(self.datasheets)]
        return found


class MockChat(LocalChat):
    """Answers with the matching passages themselves. Useful to try the tool and
    to check what the search finds, with no model installed."""

    backend_name = "mock (no AI model)"
    #: Fewer passages than a model gets, since you read them yourself.
    top_k = 3
    min_relative = 0.25

    def __init__(self, model: str = "mock") -> None:
        super().__init__(model)

    def describe(self) -> str:
        return "mock mode: no AI model, shows the matching datasheet passages"

    def new(self) -> "MockChat":
        return MockChat(self.model)

    def ask(
        self,
        question: str,
        on_text: TextCallback = lambda s: None,
        on_cite: CiteCallback = lambda s: None,
    ) -> Answer:
        self._require_datasheets()
        passages = self.find_passages(question)
        index = SourceIndex()
        parts = ["[Mock mode: no AI model. These are the datasheet passages that best "
                 "match your question.]\n"]
        facts = self.checked_facts(question)
        if facts:
            parts.append(f"\nChecked facts (read from the datasheet tables by code):\n{facts}\n")
        query = self.search_query(question)
        by_page: dict[tuple[str, int], list[str]] = {}
        for p in passages:  # best first; passages from one page are shown together
            by_page.setdefault((p.document, p.page), []).append(
                matching_lines(p, query, idf=self.index.idf)
            )
        for (document, page), excerpts in by_page.items():
            src = index.add(document, page)
            body = "\n...\n".join(excerpts)
            parts.append(f"\n[{src.number}] {src.label()}\n{body}\n")
        text = "".join(parts)
        on_text(text)
        self.turns.append((question, text))
        return Answer(text=text, sources=index.sources, stop_reason="end_turn")


class OllamaError(DatasheetError):
    pass


class OllamaTimeout(OllamaError):
    """The answer took too long. `kind` is "idle" (nothing arrived for idle_timeout
    seconds) or "deadline" (the whole answer passed the deadline); `partial` is the
    text that had arrived."""

    def __init__(self, kind: str, message: str, partial: str = "", stats: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.partial = partial
        self.stats = stats or {}


class OllamaChat(LocalChat):
    backend_name = "Ollama (local model)"
    #: Earlier question/answer pairs sent along for context.
    history_turns = 4

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str | None = None,
        num_ctx: int = 8192,
        idle_timeout: float = 120,
        deadline: float = 300,
        num_predict: int = 1024,
    ) -> None:
        super().__init__(model)
        self.base_url = normalize_url(base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL)
        self.num_ctx = num_ctx
        #: Give up when Ollama sends nothing for this many seconds (it may still be
        #: reading the prompt before the first token).
        self.idle_timeout = idle_timeout
        #: Give up when one answer takes longer than this in total, even while
        #: tokens keep arriving (a model repeating itself never goes idle).
        self.deadline = deadline
        #: Most tokens one answer may have.
        self.num_predict = num_predict
        #: Called about every `progress_every` seconds while an answer is coming:
        #: progress(elapsed_seconds, characters_so_far, seconds_to_first_token or None).
        self.progress = None
        self.progress_every = 10.0

    def describe(self) -> str:
        return f"{self.backend_name}, model {self.model}, at {self.base_url}"

    def new(self) -> "OllamaChat":
        return OllamaChat(self.model, self.base_url, self.num_ctx, self.idle_timeout,
                          self.deadline, self.num_predict)

    # --- talking to Ollama ------------------------------------------------

    def installed_models(self) -> list[str]:
        """Names of the models Ollama has downloaded. Raises OllamaError if it's not running."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            raise OllamaError(
                f"{self.base_url} answered HTTP {e.code} to /api/tags. Is that address really Ollama "
                "(check --ollama-url or $OLLAMA_HOST)?"
            ) from e
        except ValueError as e:  # JSON error: something answered, but not Ollama
            raise OllamaError(
                f"{self.base_url} answered, but not like Ollama (no JSON model list). "
                "Check --ollama-url or $OLLAMA_HOST: another program may be using that port."
            ) from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(
                f"Can't reach Ollama at {self.base_url}. Install it from https://ollama.com "
                "and make sure it's running, or use --backend mock."
            ) from e
        if not isinstance(data, dict):
            raise OllamaError(f"{self.base_url} answered, but not like Ollama (unexpected model list).")
        return [m.get("name", "") for m in data.get("models", [])]

    def choose_model(self) -> None:
        """Check that the model exists. Raises OllamaError if Ollama isn't running,
        has no models, or doesn't have this one.

        It never switches to another model: answers (and eval scores) from a model
        you didn't ask for are worse than an error.
        """
        installed = self.installed_models()
        if not installed:
            raise OllamaError(
                f"Ollama has no models yet. Download one with: ollama pull {self.model}"
            )
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if self.model in installed or wanted in installed:
            return
        raise OllamaError(
            f"Model {self.model} isn't downloaded in Ollama. Installed: {', '.join(installed)}. "
            f"Download it with: ollama pull {self.model}, or pick an installed one with --model."
        )

    def _open_stream(self, body: bytes, lines: "queue.Queue", sockets: list,
                     cancelled: threading.Event) -> None:
        """Runs in a thread: POST /api/chat and put each streamed line on `lines`."""
        try:
            url = urllib.parse.urlsplit(self.base_url)
            cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            conn = cls(url.hostname, url.port, timeout=self.idle_timeout + 5)
            conn.connect()
            sockets.append(conn.sock)
            if cancelled.is_set():  # gave up while connecting
                conn.close()
                return
            conn.request("POST", url.path + "/api/chat", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                detail = resp.read().decode(errors="replace")
                try:
                    detail = json.loads(detail).get("error", detail)
                except ValueError:
                    pass
                if resp.status == 404:
                    detail += f" (download it with: ollama pull {self.model})"
                raise OllamaError(f"Ollama error: {detail}")
            for line in resp:
                if cancelled.is_set():
                    return
                lines.put(("line", line))
            lines.put(("end", None))
        except OllamaError as e:
            lines.put(("error", e))
        except (OSError, http.client.HTTPException, ValueError) as e:
            if cancelled.is_set():
                return  # we closed the socket ourselves
            lines.put(("error", OllamaError(f"Can't reach Ollama at {self.base_url}. Is it running? ({e})")))

    def _chat_stream(self, messages: list[dict], started: float | None = None):
        """Yield Ollama's streamed chunks. Raises OllamaTimeout past idle_timeout or
        the deadline. The socket is read in a thread, so the deadline holds even while
        a read is blocked; on timeout, Ctrl-C or an error the connection is closed,
        which makes Ollama stop generating."""
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": self.num_ctx, "temperature": 0, "num_predict": self.num_predict},
        }).encode()
        started = time.monotonic() if started is None else started
        lines: queue.Queue = queue.Queue()
        sockets: list[socket.socket] = []
        cancelled = threading.Event()
        threading.Thread(target=self._open_stream, args=(body, lines, sockets, cancelled), daemon=True).start()
        last = next_progress = started
        finished = False  # saw the chunk with "done": true
        try:
            while True:
                now = time.monotonic()
                if now - started >= self.deadline:
                    raise OllamaTimeout("deadline", f"No complete answer within the {self.deadline:g} s deadline.")
                if now - last >= self.idle_timeout:
                    raise OllamaTimeout("idle", f"Ollama sent nothing for {self.idle_timeout:g} s.")
                if self.progress and now >= next_progress + self.progress_every:
                    next_progress = now
                    yield {"_progress": now - started}
                wait = min(0.25, self.deadline - (now - started), self.idle_timeout - (now - last))
                try:
                    kind, item = lines.get(timeout=max(wait, 0.01))  # short waits: Ctrl-C works on Windows
                except queue.Empty:
                    continue
                last = time.monotonic()
                if kind == "end":
                    if not finished:
                        # Ollama crashed or the connection dropped mid-answer. Without
                        # this the cut-off text would be scored as a complete answer.
                        raise OllamaError(
                            "Ollama closed the connection before the answer was complete "
                            "(did it crash or run out of memory?)."
                        )
                    return
                if kind == "error":
                    raise item
                if not item.strip():
                    continue
                try:
                    chunk = json.loads(item)
                except ValueError as e:
                    raise OllamaError(f"Ollama sent a reply that isn't valid JSON: {item[:80]!r}") from e
                if not isinstance(chunk, dict):
                    raise OllamaError(f"Ollama sent an unexpected reply: {item[:80]!r}")
                if chunk.get("error"):
                    raise OllamaError(f"Ollama error: {chunk['error']}")
                finished = finished or bool(chunk.get("done"))
                yield chunk
        finally:
            cancelled.set()
            for sock in list(sockets):  # stop Ollama generating, and unblock the reader thread
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()

    # --- asking -----------------------------------------------------------

    #: Added after the question when the first answer pasted the excerpts.
    RETRY_NOTE = (
        "Answer the question itself. Do not copy the excerpts: under \"Datasheet facts\" "
        "give only the few facts that answer the question, one per line, each ending "
        "with its label in square brackets."
    )
    #: Shown between the pasted answer and the new one.
    RETRY_MESSAGE = "\n\n[That answer copied the datasheet excerpts instead of answering. Asking again.]\n\n"

    def build_messages(self, question: str, passages: list[Passage], retry: bool = False) -> list[dict]:
        messages = [{"role": "system", "content": LOCAL_SYSTEM_PROMPT}]
        for q, a in self.turns[-self.history_turns:]:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        excerpts = "\n\n".join(
            f"[{p.label()}]\n"
            + without_asked_pin_rows(without_section_numbers(p.text), p.document, p.page,
                                     question, self.pin_tables)
            for p in passages)
        facts = self.checked_facts(question)
        checked = f"CHECKED FACTS:\n{facts}\n\n" if facts else ""
        note = f"\n\n{self.RETRY_NOTE}" if retry else ""
        messages.append({
            "role": "user",
            "content": f"{checked}Datasheet excerpts:\n\n{excerpts}\n\n---\nQuestion: {question}{note}",
        })
        return messages

    def _generate(self, messages: list[dict], on_text: TextCallback, stats: dict) -> tuple[str, str | None]:
        """One answer from Ollama: (text, done_reason). Each call has its own deadline."""
        pieces: list[str] = []
        done_reason = None
        started = time.monotonic()
        stats["seconds_to_first_token"] = None
        try:
            for chunk in self._chat_stream(messages, started):
                if "_progress" in chunk:
                    self.progress(chunk["_progress"], sum(map(len, pieces)), stats["seconds_to_first_token"])
                    continue
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    if stats["seconds_to_first_token"] is None:
                        stats["seconds_to_first_token"] = round(time.monotonic() - started, 1)
                    pieces.append(piece)
                    on_text(piece)
                if chunk.get("done"):
                    done_reason = chunk.get("done_reason")
                    stats.update(_ollama_stats(chunk))
        except OllamaTimeout as e:
            e.partial, e.stats = "".join(pieces), stats
            raise
        return "".join(pieces), done_reason

    def ask(
        self,
        question: str,
        on_text: TextCallback = lambda s: None,
        on_cite: CiteCallback = lambda s: None,
    ) -> Answer:
        self._require_datasheets()
        passages = self.find_passages(question)
        stats: dict = {}
        text, done_reason = self._generate(self.build_messages(question, passages), on_text, stats)
        result = check_answer(text, self.datasheets, self.pin_tables, self.ratings, question)
        first_attempt = None
        if done_reason != "length" and copied_excerpts(result.warnings):
            # Asking the same prompt again would give the same paste (temperature 0),
            # so the question goes again with a note; the first answer is kept.
            first_attempt = {"text": text, "warnings": result.warnings, "checks": result.checks,
                             "stats": dict(stats)}
            on_text(self.RETRY_MESSAGE)
            stats = {}
            text, done_reason = self._generate(self.build_messages(question, passages, retry=True),
                                               on_text, stats)
            result = check_answer(text, self.datasheets, self.pin_tables, self.ratings, question)
        unedited = None
        cleaned = drop_pin_doubts(text, result)
        if cleaned != text:
            unedited, text = text, cleaned
            result = check_answer(text, self.datasheets, self.pin_tables, self.ratings, question)
        self.turns.append((question, text))

        shown = {(p.document, p.page) for p in passages}
        for table, _ in mentioned_pins(question, self.pin_tables):
            shown.add((table.document, table.page))
        if rating_facts(question, self.ratings):
            shown |= {(r.document, r.page) for r in self.ratings}
        index = SourceIndex()
        for doc, start, end in parse_citations(text, [d.title for d in self.datasheets]):
            # Only list pages the model was actually shown; small models
            # sometimes make up page numbers.
            if any((doc, page) in shown for page in range(start, end + 1)):
                index.add(doc, start, end)

        searched = SourceIndex()
        for p in passages:
            searched.add(p.document, p.page)
        return Answer(
            text=text,
            sources=index.sources,
            stop_reason="max_tokens" if done_reason == "length" else "end_turn",
            pages_searched=searched.sources,
            checks=result.checks,
            warnings=result.warnings,
            unbacked_numbers=result.notes,
            checked_facts=self.checked_facts(question),
            stats=stats,
            first_attempt=first_attempt,
            unedited_text=unedited,
        )


def without_section_numbers(text: str) -> str:
    """Excerpt text for the model, with the numbers taken off section headings.

    Page 3 of the NE555 datasheet starts with '4 Pin Configuration and Functions',
    and 4 is also RESET's pin number on the D package. Asked for it, llama3.2 began
    "Datasheet facts:" with "4" and then either went on "is the pin number of RESET"
    (evals/results/2026-12-20_225351) or copied the heading and the whole page after
    it (2026-12-20_225447; 2026-12-20_020657 too). The heading's words stay, so the
    page still reads the same; verification checks against the full page text.

    Only whole-number section numbers go ('4 ', '9 '): those read like a pin number.
    Subsection numbers stay ('5.1 Absolute Maximum Ratings'). Without them the table
    titles on page 4 read like table rows, and llama3.2 copied 'Absolute Maximum
    Ratings ...' and 'MIN MAX UNIT' into its facts for io-absmax and io-recommended
    (2026-12-20_235510), which it never did with the numbers in place.
    """
    lines = []
    for line in text.splitlines():
        inner = line.strip()
        bracketed = inner.startswith("(") and inner.endswith(")")  # carried-over heading
        if bracketed:
            inner = inner[1:-1]
        if HEADING.match(inner):
            inner = re.sub(r"^\d+\.?\s+", "", inner)
            line = f"({inner})" if bracketed else inner
        lines.append(line)
    return "\n".join(lines)


def _ollama_stats(chunk: dict) -> dict:
    """Token counts and times from Ollama's last chunk (durations are in ns)."""
    out = {}
    for key, name in (("prompt_eval_count", "prompt_tokens"), ("eval_count", "output_tokens")):
        if key in chunk:
            out[name] = chunk[key]
    for key, name in (("prompt_eval_duration", "prompt_seconds"), ("eval_duration", "output_seconds"),
                      ("load_duration", "load_seconds")):
        if key in chunk:
            out[name] = round(chunk[key] / 1e9, 1)
    return out


_CITE = re.compile(
    r"\[\s*(?:(?P<doc>[^\[\]\n]*?\.pdf)\s*[,;:]?\s*)?(?:p|pp|pg|page|pages)\.?\s*"
    r"(?P<start>\d+)(?:\s*[-–]\s*(?P<end>\d+))?(?:[\s,;(][^\[\]\n]*)?\]",
    re.IGNORECASE,
)


def parse_citations(text: str, titles: list[str]) -> list[tuple[str, int, int]]:
    """Find citations like [ne555.pdf p.4], [ne555.pdf, pp. 4-5] or [p.4]."""
    by_lower = {t.lower(): t for t in titles}
    found = []
    for m in _CITE.finditer(text):
        doc = m.group("doc")
        if doc:
            doc = by_lower.get(doc.strip().lower())
        elif len(titles) == 1:
            doc = titles[0]
        if not doc:
            continue
        start = int(m.group("start"))
        end = int(m.group("end") or start)
        found.append((doc, start, max(start, end)))
    return found


def normalize_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    if url.split("//", 1)[1].startswith("0.0.0.0"):
        # OLLAMA_HOST=0.0.0.0 means "listen everywhere"; connect to localhost.
        url = url.replace("0.0.0.0", "localhost", 1)
    return url
