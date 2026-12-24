"""Loading datasheet PDFs: raw bytes for Claude, page text for the local backends."""

from __future__ import annotations

import base64
import io
import logging
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

PDF_MAGIC = b"%PDF-"


class DatasheetError(Exception):
    """A datasheet could not be loaded. The message is safe to show the user."""


@dataclass(frozen=True)
class Datasheet:
    path: Path
    data: bytes = field(repr=False)

    @property
    def title(self) -> str:
        return self.path.name

    @property
    def size(self) -> int:
        return len(self.data)

    @cached_property
    def pages(self) -> list[str]:
        """The text of each page (index 0 is page 1). Empty for scanned pages."""
        from pypdf import PdfReader

        # pypdf logs a warning for every odd object in real-world PDFs; keep the chat clean.
        logging.getLogger("pypdf").setLevel(logging.ERROR)
        try:
            reader = PdfReader(io.BytesIO(self.data))
            return [(page.extract_text() or "").strip() for page in reader.pages]
        except Exception as e:  # pypdf raises many types for damaged files
            raise DatasheetError(f"Couldn't read the text in {self.title}: {e}") from e

    @property
    def has_text(self) -> bool:
        return any(self.pages)

    def to_document_block(self) -> dict:
        """A PDF document block for Claude, with citations on, so answers cite pages."""
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.b64encode(self.data).decode("ascii"),
            },
            "title": self.title,
            "citations": {"enabled": True},
        }


def load_datasheet(path: str | Path) -> Datasheet:
    p = Path(path).expanduser()
    if p.is_dir():
        raise DatasheetError(f"{p} is a folder, not a PDF. Give a .pdf file, or use a glob like {p / '*.pdf'}")
    if not p.is_file():
        raise DatasheetError(f"No such file: {p}")
    if p.suffix.lower() != ".pdf":
        raise DatasheetError(f"Not a PDF: {p.name}")
    try:
        raw = p.read_bytes()
    except OSError as e:  # permission denied, file locked by another program, disk error
        raise DatasheetError(f"Can't read {p.name}: {e.strerror or e}. Is it open in another program?") from e
    if not raw:
        raise DatasheetError(f"{p.name} is empty (0 bytes). Was the download or copy interrupted?")
    if not raw.startswith(PDF_MAGIC):
        raise DatasheetError(f"{p.name} does not look like a PDF file")
    return Datasheet(path=p.resolve(), data=raw)


def expand_paths(args: list[str]) -> list[Path]:
    """Turn file, folder and glob arguments into a sorted list of PDF paths."""
    found: list[Path] = []
    for arg in args:
        p = Path(arg).expanduser()
        if p.is_dir():
            found.extend(sorted(q for q in p.iterdir() if q.suffix.lower() == ".pdf"))
        elif any(ch in arg for ch in "*?["):
            base = Path(p.anchor) if p.is_absolute() else Path(".")
            pattern = str(p.relative_to(p.anchor)) if p.is_absolute() else arg
            # '*.pdf' finds 'B.PDF' on every system, as a folder argument does
            # (Windows globs ignore case anyway; Linux and macOS would not).
            kwargs = {"case_sensitive": False} if sys.version_info >= (3, 12) else {}
            found.extend(sorted(base.glob(pattern, **kwargs)))
        else:
            found.append(p)
    # Keep order, drop duplicates.
    seen: set[Path] = set()
    unique = []
    for p in found:
        key = p.resolve() if p.exists() else p
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique
