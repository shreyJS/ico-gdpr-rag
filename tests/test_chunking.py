from app.chunking import chunk_document

DOC = "Intro paragraph.\n\n## Retention\n\n" + "\n\n".join(
    f"Sentence number {i}. " * 6 for i in range(20)
)


def test_chunks_respect_max_size_and_keep_section():
    chunks = chunk_document(DOC, title="T", url="u", doc_id="d", max_chars=400, overlap=50)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 + 60 for c in chunks)  # max + overlap allowance
    assert {c.section for c in chunks} == {"", "Retention"}


def test_ids_unique_and_no_empty_chunks():
    chunks = chunk_document(DOC, title="T", url="u", doc_id="d", max_chars=400)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.text.strip() for c in chunks)


def test_overlap_repeats_tail_of_previous_chunk():
    chunks = chunk_document(DOC, title="T", url="u", doc_id="d", max_chars=400, overlap=80)
    same_section = [c for c in chunks if c.section == "Retention"]
    tail = same_section[0].text[-30:]
    assert tail in same_section[1].text


def test_empty_text_gives_no_chunks():
    assert chunk_document("   \n\n  ", title="T", url="u", doc_id="d") == []
