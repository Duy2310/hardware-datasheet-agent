from __future__ import annotations

import pytest

from datasheet_agent.demo import DEMO_PAGES, write_pdf


@pytest.fixture
def make_pdf(tmp_path):
    """Write a text PDF: make_pdf("name.pdf", ["page 1 text", "page 2 text"])."""

    def make(name: str = "part.pdf", pages: list[str] | None = None):
        return write_pdf(pages or ["Example datasheet page"], tmp_path / name)

    return make


@pytest.fixture
def demo_pdf(make_pdf):
    return make_pdf("dm1117.pdf", DEMO_PAGES)
