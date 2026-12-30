"""Vector store abstraction: Chroma (persistent) in production, in-memory for tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import chromadb
import numpy as np


@dataclass
class Hit:
    id: str
    doc_id: int
    filename: str
    chunk: int
    text: str
    score: float  # cosine similarity, higher is better
    rerank: float | None = None  # 0-10 relevance after reranking


class VectorStore(Protocol):
    def add(
        self, doc_id: int, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None: ...
    def search(self, vector: list[float], k: int) -> list[Hit]: ...
    def delete_document(self, doc_id: int) -> None: ...
    def count(self) -> int: ...


class ChromaStore:
    def __init__(self, path: str, collection: str = "chunks") -> None:
        self._client = chromadb.PersistentClient(path=path)
        self._col = self._client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self, doc_id: int, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None:
        if not chunks:
            return
        self._col.add(
            ids=[f"{doc_id}:{i}" for i in range(len(chunks))],
            embeddings=vectors,
            documents=chunks,
            metadatas=[
                {"doc_id": doc_id, "filename": filename, "chunk": i} for i in range(len(chunks))
            ],
        )

    def search(self, vector: list[float], k: int) -> list[Hit]:
        n = self._col.count()
        if n == 0:
            return []
        r = self._col.query(
            query_embeddings=[vector],
            n_results=min(k, n),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(id=i, doc_id=int(m["doc_id"]), filename=str(m["filename"]), chunk=int(m["chunk"]),
                text=d, score=round(1.0 - float(dist), 4))
            for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0], strict=True)
        ]  # fmt: skip

    def delete_document(self, doc_id: int) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._col.count()


class MemoryStore:
    """Tiny numpy implementation of the same interface (tests, no disk)."""

    def __init__(self) -> None:
        self._rows: list[tuple[str, int, str, int, str]] = []
        self._vecs: list[list[float]] = []

    def add(
        self, doc_id: int, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None:
        for i, (c, v) in enumerate(zip(chunks, vectors, strict=True)):
            self._rows.append((f"{doc_id}:{i}", doc_id, filename, i, c))
            self._vecs.append(v)

    def search(self, vector: list[float], k: int) -> list[Hit]:
        if not self._vecs:
            return []
        m, q = np.array(self._vecs), np.array(vector)
        denom = np.linalg.norm(m, axis=1) * (np.linalg.norm(q) or 1.0)
        denom[denom == 0] = 1.0
        sims = (m @ q) / denom
        return [
            Hit(self._rows[i][0], self._rows[i][1], self._rows[i][2], self._rows[i][3], self._rows[i][4], round(float(sims[i]), 4))
            for i in np.argsort(-sims)[:k]
        ]  # fmt: skip

    def delete_document(self, doc_id: int) -> None:
        keep = [i for i, r in enumerate(self._rows) if r[1] != doc_id]
        self._rows = [self._rows[i] for i in keep]
        self._vecs = [self._vecs[i] for i in keep]

    def count(self) -> int:
        return len(self._rows)
