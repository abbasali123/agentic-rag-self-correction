"""Application service: ingest documents, answer questions, keep history."""

from __future__ import annotations

import hashlib
import logging
import time

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from agentic_rag.config import Settings
from agentic_rag.db import DocumentRow, QueryLogRow
from agentic_rag.errors import NotFoundError, ValidationError
from agentic_rag.graph import Pipeline
from agentic_rag.ingest import read_text, split
from agentic_rag.schemas import AskOut, DocumentOut, Source, TraceStep
from agentic_rag.vectorstore import VectorStore

log = logging.getLogger(__name__)


class RagService:
    def __init__(
        self, settings: Settings, sessions: sessionmaker, store: VectorStore, llm, embedder
    ):
        self.settings, self.sessions, self.store, self.embedder = (
            settings,
            sessions,
            store,
            embedder,
        )
        self.pipeline = Pipeline(llm, embedder, store, settings, titles=self._titles)

    def _titles(self) -> list[str]:
        with self.sessions() as s:
            return [d.filename for d in s.scalars(select(DocumentRow).limit(50))]

    # ---- documents
    def add_document(self, filename: str, data: bytes) -> DocumentOut:
        text = read_text(filename, data, self.settings.max_upload_mb)
        digest = hashlib.sha256(text.encode()).hexdigest()
        with self.sessions() as s:
            if s.scalar(select(DocumentRow).where(DocumentRow.content_hash == digest)):
                raise ValidationError("This document is already in the knowledge base.")
            chunks = split(text, self.settings.chunk_size, self.settings.chunk_overlap)
            if not chunks:
                raise ValidationError("No text to index.")
            row = DocumentRow(filename=filename[:255], content_hash=digest, n_chunks=len(chunks))
            s.add(row)
            s.flush()
            try:
                self.store.add(row.id, row.filename, chunks, self.embedder.embed_documents(chunks))
            except Exception:
                s.rollback()
                self.store.delete_document(row.id)
                raise
            s.commit()
            log.info("indexed %s (%d chunks)", row.filename, len(chunks))
            return DocumentOut.model_validate(row, from_attributes=True)

    def list_documents(self) -> list[DocumentOut]:
        with self.sessions() as s:
            rows = s.scalars(
                select(DocumentRow).order_by(DocumentRow.created_at.desc(), DocumentRow.id.desc())
            )
            return [DocumentOut.model_validate(r, from_attributes=True) for r in rows]

    def delete_document(self, doc_id: int) -> None:
        with self.sessions() as s:
            row = s.get(DocumentRow, doc_id)
            if not row:
                raise NotFoundError("Document not found.")
            self.store.delete_document(doc_id)
            s.delete(row)
            s.commit()

    # ---- questions
    def ask(self, question: str) -> AskOut:
        question = question.strip()
        if len(question) < 2:
            raise ValidationError("Ask a question.")
        t0 = time.perf_counter()
        r = self.pipeline.run(question)
        ms = int((time.perf_counter() - t0) * 1000)
        with self.sessions() as s:
            row = QueryLogRow(
                question=question, answer=r["answer"], retrieval_used=r["retrieval_used"],
                grounded=r["grounded"], abstained=r["abstained"], iterations=r["iterations"],
                duration_ms=ms, queries=r["queries"],
                sources=[x.model_dump() for x in r["sources"]],
                trace=[x.model_dump() for x in r["trace"]],
            )  # fmt: skip
            s.add(row)
            s.commit()
            return self._out(row)

    def history(self, limit: int = 50) -> list[AskOut]:
        with self.sessions() as s:
            rows = s.scalars(select(QueryLogRow).order_by(QueryLogRow.id.desc()).limit(limit))
            return [self._out(r) for r in rows]

    def get_query(self, qid: int) -> AskOut:
        with self.sessions() as s:
            row = s.get(QueryLogRow, qid)
            if not row:
                raise NotFoundError("Query not found.")
            return self._out(row)

    @staticmethod
    def _out(row: QueryLogRow) -> AskOut:
        return AskOut(
            id=row.id, question=row.question, answer=row.answer,
            retrieval_used=row.retrieval_used, grounded=row.grounded, abstained=row.abstained,
            sources=[Source(**x) for x in row.sources], queries=row.queries,
            trace=[TraceStep(**x) for x in row.trace], iterations=row.iterations,
            duration_ms=row.duration_ms, created_at=row.created_at,
        )  # fmt: skip

    def load_samples(self, folder) -> int:
        """Index the bundled sample handbook (skips files already present)."""
        n = 0
        for p in sorted(folder.glob("*.md")):
            try:
                self.add_document(p.name, p.read_bytes())
                n += 1
            except ValidationError:
                pass
        return n
