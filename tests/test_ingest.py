from pathlib import Path

from app.ingest import build_chunks, embedding_text
from scripts.fetch_docs import html_to_text

HTML = (
    """<html><head><title>x</title></head><body><nav>MENU LINKS</nav><main>
<h1>Storage limitation</h1><p>You must not keep personal data longer than needed. """
    + ("Set retention periods. " * 30)
    + """</p><h2>Retention</h2><ul><li>Review data regularly</li></ul>
<p>Erase or anonymise data when no longer needed.</p></main><footer>FOOTER</footer></body></html>"""
)


def test_html_to_text_strips_chrome_and_marks_headings():
    title, body = html_to_text(HTML)
    assert title == "Storage limitation"
    assert "MENU LINKS" not in body and "FOOTER" not in body
    assert "## Retention" in body and "- Review data regularly" in body


def test_build_chunks_reads_header_metadata(tmp_path: Path):
    title, body = html_to_text(HTML)
    (tmp_path / "doc.txt").write_text(
        f"TITLE: {title}\nURL: https://ico.org.uk/x\n\n{body}", encoding="utf-8"
    )
    chunks = build_chunks(tmp_path)
    assert chunks and all(c.url == "https://ico.org.uk/x" for c in chunks)
    assert embedding_text(chunks[0]).startswith("Storage limitation")
