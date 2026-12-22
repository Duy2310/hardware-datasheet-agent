"""Command-line chat: load datasheet PDFs and ask troubleshooting questions."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .base import BaseChat, Source
from .library import DatasheetError, expand_paths, load_datasheet

HELP = """\
Commands:
  /load <file|folder|glob>   add datasheet PDFs (e.g. /load datasheets/*.pdf)
  /list                      show loaded datasheets
  /new                       start a new chat (forgets questions and datasheets)
  /help                      show this help
  /quit                      exit (or Ctrl-D)
Anything else is a question about the loaded datasheets."""

BACKENDS = ("auto", "mock", "ollama", "claude")
DEFAULT_DIR = Path("datasheets")

NOT_SIGNED_IN = "Not signed in to the Claude API. Run `ant auth login` or set ANTHROPIC_API_KEY."

_color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _style(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _color else text


def dim(text: str) -> str:
    return _style(text, "2")


def bold(text: str) -> str:
    return _style(text, "1")


def red(text: str) -> str:
    return _style(text, "31")


def yellow(text: str) -> str:
    return _style(text, "33")


def size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 100_000 else f"{max(1, round(n / 1000))} KB"


# --- choosing a backend ------------------------------------------------------


def make_chat(backend: str, model: str | None, effort: str | None, ollama_url: str | None) -> BaseChat:
    """Build the chat for --backend. Raises DatasheetError with advice if it can't."""
    from .local import MockChat, OllamaChat, OllamaError

    if backend == "mock":
        return MockChat()

    if backend in ("ollama", "auto"):
        chat = OllamaChat(**({"model": model} if model else {}), base_url=ollama_url)
        try:
            note = chat.choose_model()
        except OllamaError as e:
            if backend == "ollama":
                raise
            print(yellow(f"{e}\nStarting in mock mode (no AI model) for now.\n"))
            return MockChat()
        if note:
            print(yellow(note))
        return chat

    if backend == "claude":
        import importlib.util

        if importlib.util.find_spec("anthropic") is None:
            raise DatasheetError(
                'The Claude backend needs the anthropic package: pip install -e ".[claude]"'
            )
        from .claude_backend import DEFAULT_EFFORT, ClaudeChat

        kwargs = {"model": model} if model else {}
        return ClaudeChat(effort=effort or DEFAULT_EFFORT, **kwargs)

    raise DatasheetError(f"Unknown backend {backend!r}; choose from {', '.join(BACKENDS)}")


def claude_error_message(e: Exception) -> str | None:
    """A friendly message for a Claude API error, or None if it isn't one."""
    try:
        import anthropic
    except ImportError:
        return None
    if isinstance(e, anthropic.AuthenticationError):
        return NOT_SIGNED_IN
    if isinstance(e, TypeError) and "authentication" in str(e):
        return NOT_SIGNED_IN  # the SDK found no credentials at all
    if isinstance(e, anthropic.BadRequestError):
        return f"The API rejected the request: {e.message}"
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited, even after retries. Wait a bit and ask again."
    if isinstance(e, anthropic.APIStatusError):
        return f"API error {e.status_code}: {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Couldn't reach the Claude API. Check your network connection."
    return None


# --- commands ----------------------------------------------------------------


def load_into(chat: BaseChat, args: list[str]) -> None:
    paths = expand_paths(args)
    if not paths:
        print(red("No PDFs found."))
        return
    for p in paths:
        try:
            sheet = load_datasheet(p)
            chat.add_datasheet(sheet)
        except DatasheetError as e:
            print(red(f"  ✗ {e}"))
            continue
        print(f"  ✓ {sheet.title} {dim(f'({size(sheet.size)})')}")


def list_datasheets(chat: BaseChat) -> None:
    if not chat.datasheets:
        print(dim("No datasheets loaded. Use /load <file.pdf>."))
        return
    for d in chat.datasheets:
        print(f"  • {d.title} {dim(f'({size(d.size)})')}")
    print(dim(f"  total {size(chat.total_pdf_bytes)}"))


def ask(chat: BaseChat, question: str) -> None:
    def on_cite(sources: list[Source]) -> None:
        print(dim("".join(f"[{s.number}]" for s in sources)), end="", flush=True)

    print()
    try:
        answer = chat.ask(question, on_text=lambda t: print(t, end="", flush=True), on_cite=on_cite)
    except KeyboardInterrupt:
        print(red("\n[stopped]"))
        return
    except DatasheetError as e:
        print(red(str(e)))
        return
    except Exception as e:
        message = claude_error_message(e)
        if message is None:
            raise
        print(red(message))
        return

    print()
    if answer.stop_reason == "refusal":
        cat = f" ({answer.refusal_category})" if answer.refusal_category else ""
        print(red(f"[The model declined to answer this{cat}. Try rephrasing the question.]"))
    elif answer.stop_reason == "max_tokens":
        print(red("[The answer was cut off at the length limit.]"))
    if answer.checked_facts:
        print(bold("\nChecked facts") + dim(" (read from the datasheet tables by code, not by the model):"))
        for line in answer.checked_facts.splitlines():
            print(f"  {line}" if line.strip() else "")
    if answer.sources and not answer.text.startswith("[Mock mode"):
        print(dim("\nSources:"))
        for s in answer.sources:
            print(dim(f"  [{s.number}] {s.label()}"))
    if answer.pages_searched:
        print(dim("Pages given to the model: " + "; ".join(s.label() for s in answer.pages_searched)))
    if answer.warnings:
        print(yellow("\nVerification: these parts of the answer don't match the datasheet:"))
        for w in answer.warnings:
            print(yellow(f"  ⚠ {w}"))
        print(dim("  Other statements were not checked."))
    elif answer.checks:
        items = "1 item" if answer.checks == 1 else f"{answer.checks} items"
        print(dim(f"Verification: ✓ {items} (pin numbers, values, quotes) matched the "
                  "datasheet. Other statements were not checked."))
    elif answer.pages_searched:
        print(yellow("Verification: nothing checkable found (no pin number, value or quote "
                     "recognized), so this answer is unverified."))
    if answer.unbacked_numbers:
        print(dim("Not from the datasheet text (the model's own advice, check before relying on it): "
                  + ", ".join(answer.unbacked_numbers)))
    if answer.served_by:
        print(dim(f"(answered by {answer.served_by})"))
    print()


# --- main --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="datasheet-agent",
        description="Ask troubleshooting questions about component datasheets (PDF).",
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        help=f"datasheet PDFs, folders or globs to load (default: ./{DEFAULT_DIR}/ if it has PDFs)",
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=BACKENDS,
        default=os.environ.get("DATASHEET_AGENT_BACKEND", "auto"),
        help="auto (default): Ollama if it's running, else mock. "
        "mock: no AI, shows matching passages. ollama: free local model. "
        "claude: Claude API (paid).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=os.environ.get("DATASHEET_AGENT_MODEL"),
        help="model name (Ollama default: llama3.1:8b; Claude default: claude-opus-5-5)",
    )
    parser.add_argument(
        "--ollama-url",
        help="where Ollama runs (default: $OLLAMA_HOST or http://localhost:11434)",
    )
    parser.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        help="Claude backend only: how hard Claude thinks (default: high)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="load a built-in demo datasheet for a made-up regulator, to try the tool",
    )
    parser.add_argument("-q", "--question", help="ask one question, print the answer and exit")
    args = parser.parse_args(argv)

    try:
        chat = make_chat(args.backend, args.model, args.effort, args.ollama_url)
    except DatasheetError as e:
        print(red(str(e)))
        return 1

    to_load = list(args.pdfs)
    if args.demo:
        from .demo import demo_datasheet_path

        to_load.append(str(demo_datasheet_path()))
    if not to_load and DEFAULT_DIR.is_dir() and expand_paths([str(DEFAULT_DIR)]):
        to_load = [str(DEFAULT_DIR)]
    if to_load:
        print(bold("Loading datasheets:"))
        load_into(chat, to_load)

    if args.question:
        ask(chat, args.question)
        return 0

    try:
        import readline  # noqa: F401  (arrow keys and history in input())
    except ImportError:
        pass

    print(bold("\nHardware & Datasheet Troubleshooting Agent"))
    print(dim(f"{chat.describe()}. Type /help for commands.\n"))

    while True:
        try:
            line = input(bold("you› ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        if cmd in ("/quit", "/exit"):
            return 0
        if cmd == "/help":
            print(HELP)
        elif cmd == "/load":
            if rest.strip():
                load_into(chat, rest.split())
            else:
                print(red("Usage: /load <file|folder|glob>"))
        elif cmd == "/list":
            list_datasheets(chat)
        elif cmd == "/new":
            chat = chat.new()
            print(dim("New chat started. Load datasheets with /load."))
        elif cmd.startswith("/"):
            print(red(f"Unknown command {cmd}. Type /help."))
        else:
            ask(chat, line)


if __name__ == "__main__":
    sys.exit(main())
