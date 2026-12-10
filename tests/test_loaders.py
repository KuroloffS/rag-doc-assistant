from rag.chunking import chunk_sections
from rag.loaders import Section, clean_text, load_documents, load_html, load_markdown


def test_markdown_is_split_by_heading(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n\nIntro text.\n\n## Fees\n\nThe fee is $5.\n\n## Limits\n\nMax $100.\n")
    sections = load_markdown(path)
    assert [s.title for s in sections] == ["Guide", "Guide / Fees", "Guide / Limits"]
    assert sections[1].text == "The fee is $5."
    assert all(s.source == "guide.md" for s in sections)


def test_html_keeps_visible_text_only(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(
        "<html><head><title>Help</title><script>var x=1;</script></head>"
        "<body><nav>menu</nav><p>Refunds take 5 days.</p></body></html>"
    )
    [section] = load_html(path)
    assert section.title == "Help"
    assert "Refunds take 5 days." in section.text
    assert "var x" not in section.text and "menu" not in section.text


def test_clean_text_collapses_whitespace():
    assert clean_text("a  \t b\n\n\n\nc ") == "a b\n\nc"


def test_sample_documents_load(settings):
    sections = load_documents(settings.docs_dir)
    assert {s.source for s in sections} >= {"account-fees.md", "personal-loans.md"}


def test_chunks_have_stable_ids_and_respect_size():
    sections = [Section(text="word " * 500, source="a.txt")]
    first = chunk_sections(sections, chunk_size=300, chunk_overlap=50)
    second = chunk_sections(sections, chunk_size=300, chunk_overlap=50)
    assert len(first) > 1
    assert [c.id for c in first] == [c.id for c in second]
    assert all(len(c.text) <= 300 for c in first)
