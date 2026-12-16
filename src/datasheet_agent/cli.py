"""Command-line chat: load datasheet PDFs and ask troubleshooting questions."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import anthropic

from .library import DatasheetError, expand_paths, load_datasheet
from .session import DEFAULT_EFFORT, DEFAULT_MODEL, EFFORT_LEVELS, DatasheetChat, Source

HELP = """\
Commands:
  /load <file|folder|glob>   add datasheet PDFs (e.g. /load datasheets/*.pdf)
  /list                      show loaded datasheets
  /new                       start a new chat (forgets questions and datasheets)
  /help                      show this help
  /quit                      exit (or Ctrl-D)
Anything else is a question about the loaded datasheets."""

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


def size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 100_000 else f"{max(1, round(n / 1000))} KB"


def load_into(chat: DatasheetChat, args: list[str]) -> None:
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


def list_datasheets(chat: DatasheetChat) -> None:
    if not chat.datasheets:
        print(dim("No datasheets loaded. Use /load <file.pdf>."))
        return
    for d in chat.datasheets:
        print(f"  • {d.title} {dim(f'({size(d.size)})')}")
    print(dim(f"  total {size(chat.total_pdf_bytes)}"))


def ask(chat: DatasheetChat, question: str) -> None:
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
    except anthropic.AuthenticationError:
        print(red(NOT_SIGNED_IN))
        return
    except TypeError as e:
        # The SDK raises TypeError when it finds no credentials at all.
        if "authentication" not in str(e):
            raise
        print(red(NOT_SIGNED_IN))
        return
    except anthropic.BadRequestError as e:
        print(red(f"The API rejected the request: {e.message}"))
        return
    except anthropic.RateLimitError:
        print(red("Rate limited, even after retries. Wait a bit and ask again."))
        return
    except anthropic.APIStatusError as e:
        print(red(f"API error {e.status_code}: {e.message}"))
        return
    except anthropic.APIConnectionError:
        print(red("Couldn't reach the Claude API. Check your network connection."))
        return

    print()
    if answer.stop_reason == "refusal":
        cat = f" ({answer.refusal_category})" if answer.refusal_category else ""
        print(red(f"[Claude declined to answer this{cat}. Try rephrasing the question.]"))
    elif answer.stop_reason == "max_tokens":
        print(red("[The answer was cut off at the length limit.]"))
    if answer.sources:
        print(dim("\nSources:"))
        for s in answer.sources:
            print(dim(f"  [{s.number}] {s.label()}"))
    if answer.served_by:
        print(dim(f"(answered by {answer.served_by})"))
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="datasheet-agent",
        description="Ask troubleshooting questions about component datasheets (PDF).",
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        help=f"datasheet PDFs, folders or globs to load (default: ./{DEFAULT_DIR}/ if it exists)",
    )
    parser.add_argument("--model", default=os.environ.get("DATASHEET_AGENT_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--effort",
        choices=EFFORT_LEVELS,
        default=DEFAULT_EFFORT,
        help="how hard Claude thinks before answering (default: %(default)s)",
    )
    parser.add_argument("-q", "--question", help="ask one question, print the answer and exit")
    args = parser.parse_args(argv)

    chat = DatasheetChat(anthropic.Anthropic(), model=args.model, effort=args.effort)

    to_load = args.pdfs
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
    print(dim(f"model {chat.model}, effort {chat.effort}. Type /help for commands.\n"))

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
            chat = DatasheetChat(chat.client, model=chat.model, effort=chat.effort)
            print(dim("New chat started. Load datasheets with /load."))
        elif cmd.startswith("/"):
            print(red(f"Unknown command {cmd}. Type /help."))
        else:
            ask(chat, line)


if __name__ == "__main__":
    sys.exit(main())
