import pytest

from agentic_rag.embeddings import HashEmbeddings
from agentic_rag.errors import ValidationError
from agentic_rag.ingest import read_text, split
from agentic_rag.vectorstore import ChromaStore, MemoryStore


def test_read_text_validates():
    with pytest.raises(ValidationError):
        read_text("a.md", b"", 10)
    with pytest.raises(ValidationError):
        read_text("a.exe", b"x", 10)
    with pytest.raises(ValidationError):
        read_text("a.txt", b"x" * (2 * 1024 * 1024), 1)
    with pytest.raises(ValidationError):
        read_text("a.pdf", b"not a pdf", 10)
    assert read_text("a.md", "héllo".encode(), 1) == "héllo"


def test_split_respects_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = split(text, 400, 50)
    assert len(chunks) > 3 and all(len(c) <= 400 for c in chunks)


@pytest.mark.parametrize("make", [lambda p: MemoryStore(), lambda p: ChromaStore(str(p / "c"))])
def test_store_search_and_delete(tmp_path, make):
    store, emb = make(tmp_path), HashEmbeddings()
    docs = {
        1: ["paid time off accrues monthly", "expense limits for meals"],
        2: ["security incident severity levels"],
    }
    for did, chunks in docs.items():
        store.add(did, f"d{did}.md", chunks, emb.embed_documents(chunks))
    assert store.count() == 3
    top = store.search(emb.embed_query("how does paid time off accrue"), 2)
    assert top[0].doc_id == 1 and top[0].chunk == 0
    store.delete_document(1)
    assert store.count() == 1
    assert {h.doc_id for h in store.search(emb.embed_query("paid time off"), 5)} == {2}


def test_empty_store_returns_nothing(tmp_path):
    assert ChromaStore(str(tmp_path / "e")).search([0.1] * 384, 3) == []
