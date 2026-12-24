import base64
import sys

import pytest

from datasheet_agent.library import DatasheetError, expand_paths, load_datasheet


def test_pages_and_document_block(make_pdf):
    sheet = load_datasheet(make_pdf("ne555.pdf", ["Pin 4 RESET", "VCC 4.5 V to 16 V"]))
    assert sheet.title == "ne555.pdf"
    assert len(sheet.pages) == 2
    assert "RESET" in sheet.pages[0] and "16 V" in sheet.pages[1]
    block = sheet.to_document_block()
    assert block["citations"] == {"enabled": True}
    assert base64.b64decode(block["source"]["data"]) == sheet.data


@pytest.mark.parametrize(
    "name,data,msg",
    [("a.txt", b"%PDF-1.4", "Not a PDF"), ("a.pdf", b"hello", "does not look like a PDF")],
)
def test_rejects_non_pdfs(tmp_path, name, data, msg):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(DatasheetError, match=msg):
        load_datasheet(tmp_path / name)


def test_missing_file(tmp_path):
    with pytest.raises(DatasheetError, match="No such file"):
        load_datasheet(tmp_path / "nope.pdf")


def test_damaged_pdf_text(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4\ngarbage")
    sheet = load_datasheet(tmp_path / "bad.pdf")
    with pytest.raises(DatasheetError, match="Couldn't read"):
        sheet.pages


def test_expand_paths(make_pdf, tmp_path, monkeypatch):
    a, b = make_pdf("a.pdf"), make_pdf("b.PDF")
    (tmp_path / "notes.txt").write_text("x")
    assert expand_paths([str(tmp_path)]) == [a, b]
    monkeypatch.chdir(tmp_path)
    # Globs ignore case on every system, as Windows always did (this failed there).
    if sys.version_info >= (3, 12):
        assert [p.name for p in expand_paths(["*.pdf", "a.pdf"])] == ["a.pdf", "b.PDF"]


def test_folder_gets_its_own_message(tmp_path):
    (tmp_path / "sheets.pdf").mkdir()  # even a folder named like a PDF
    with pytest.raises(DatasheetError, match="is a folder, not a PDF"):
        load_datasheet(tmp_path / "sheets.pdf")


def test_empty_file_gets_its_own_message(tmp_path):
    (tmp_path / "empty.pdf").write_bytes(b"")
    with pytest.raises(DatasheetError, match="is empty .0 bytes"):
        load_datasheet(tmp_path / "empty.pdf")


def test_unreadable_file_gets_its_own_message(tmp_path, monkeypatch):
    (tmp_path / "locked.pdf").write_bytes(b"%PDF-1.4")

    def deny(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(type(tmp_path), "read_bytes", deny)
    with pytest.raises(DatasheetError, match=r"Can't read locked.pdf: Permission denied.*another program"):
        load_datasheet(tmp_path / "locked.pdf")
