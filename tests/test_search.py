from datasheet_agent.demo import DEMO_PAGES
from datasheet_agent.search import Passage, PassageIndex, matching_lines, split_page, tokenize


def demo_index():
    return PassageIndex([
        Passage("dm1117.pdf", n, chunk)
        for n, page in enumerate(DEMO_PAGES, 1)
        for chunk in split_page(page)
    ])


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What is the 3.3 V output of the LDO?") == ["3.3", "v", "output", "ldo"]
    assert tokenize("Maximum ratings, typical") == ["max", "rating", "typ"]


def test_split_page_limits_size():
    chunks = split_page("\n".join(f"line {i} " + "x" * 50 for i in range(100)), limit=300)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) > 10
    assert split_page("y" * 1000, limit=300)[0] == "y" * 300


def test_search_finds_the_right_page():
    idx = demo_index()
    assert idx.search("ceramic capacitor oscillation ESR")[0].page == 3
    assert idx.search("absolute maximum input voltage")[0].page == 2
    assert idx.search("which pin is the tab connected to")[0].page == 1
    assert idx.search("zebra") == []


def test_search_budget_and_weights():
    idx = demo_index()
    found = idx.search("voltage", top_k=10, budget_chars=800, min_relative=0)
    assert sum(len(p.text) for p in found) <= 800 or len(found) == 1
    # A low-weight previous question doesn't outrank the current one.
    best = idx.search([("tab pin", 1.0), ("ceramic capacitor ESR", 0.3)])[0]
    assert "Tab" in best.text


def test_matching_lines():
    p = Passage("x.pdf", 1, "Title\nVIN max 15 V\nnext line\nunrelated\nother")
    assert matching_lines(p, "VIN max") == "VIN max 15 V\nnext line"
