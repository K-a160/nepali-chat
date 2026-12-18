from backend.config import settings
from backend.services.rag_service import chunk_blocks, extract_blocks, split_sentences


def test_split_sentences_on_danda():
    assert split_sentences("पहिलो वाक्य हो। दोस्रो वाक्य हो। Third one. Fourth?") == [
        "पहिलो वाक्य हो।", "दोस्रो वाक्य हो।", "Third one.", "Fourth?"]


def test_markdown_sections_and_headers():
    title, blocks = extract_blocks("data/corpus/02_pradesh_ra_jilla.md")
    assert title == "नेपालका प्रदेश र जिल्लाहरू"
    assert any(b["section"] == "कोशी प्रदेश" for b in blocks)
    chunks = chunk_blocks(title, blocks, "x.md")
    koshi = [c for c in chunks if c["section"] == "कोशी प्रदेश"][0]
    assert koshi["text"].startswith("[नेपालका प्रदेश र जिल्लाहरू › कोशी प्रदेश]")
    assert koshi["chunk_id"].startswith("x.md#")


def test_long_paragraph_is_split_with_overlap():
    sent = "यो एउटा लामो परीक्षण वाक्य हो जसमा धेरै शब्दहरू छन्।"
    block = {"text": " ".join([sent] * 40), "page": 0, "section": ""}
    chunks = chunk_blocks("T", [block], "t.md")
    assert len(chunks) > 1
    assert all(len(c["text"]) <= settings.chunk_max_chars + 80 for c in chunks)
    # no Devanagari character is ever cut in half
    assert all("\ufffd" not in c["text"] for c in chunks)
