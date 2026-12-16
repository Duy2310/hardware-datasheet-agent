"""Loading datasheet PDFs and turning them into Claude document blocks."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

# The Messages API caps a request at 32 MB. Base64 grows a file by 4/3, and the
# conversation text needs room too, so keep the raw PDFs well under that.
MAX_TOTAL_PDF_BYTES = 22 * 1024 * 1024

PDF_MAGIC = b"%PDF-"


class DatasheetError(Exception):
    """A datasheet could not be loaded. The message is safe to show the user."""


@dataclass(frozen=True)
class Datasheet:
    path: Path
    size: int
    data_b64: str

    @property
    def title(self) -> str:
        return self.path.name

    def to_document_block(self) -> dict:
        """A PDF document block with citations on, so answers cite page numbers."""
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": self.data_b64,
            },
            "title": self.title,
            "citations": {"enabled": True},
        }


def load_datasheet(path: str | Path) -> Datasheet:
    p = Path(path).expanduser()
    if not p.is_file():
        raise DatasheetError(f"No such file: {p}")
    if p.suffix.lower() != ".pdf":
        raise DatasheetError(f"Not a PDF: {p.name}")
    raw = p.read_bytes()
    if not raw.startswith(PDF_MAGIC):
        raise DatasheetError(f"{p.name} does not look like a PDF file")
    if len(raw) > MAX_TOTAL_PDF_BYTES:
        raise DatasheetError(
            f"{p.name} is {len(raw) / 1e6:.1f} MB; the limit is "
            f"{MAX_TOTAL_PDF_BYTES / 1e6:.0f} MB. Try splitting out the chapters you need."
        )
    return Datasheet(path=p.resolve(), size=len(raw), data_b64=base64.b64encode(raw).decode("ascii"))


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
            found.extend(sorted(base.glob(pattern)))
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
