"""Wire settings, database, vector store and models into a RagService."""

from __future__ import annotations

from agentic_rag.config import Settings, configure_environment
from agentic_rag.db import Base, make_engine, make_session_factory
from agentic_rag.llm import get_embedder, get_llm
from agentic_rag.service import RagService
from agentic_rag.vectorstore import ChromaStore


def build_service(settings: Settings, store=None, llm=None, embedder=None) -> RagService:
    configure_environment(settings)
    engine = make_engine(settings.database_url)
    if settings.auto_create_tables:
        Base.metadata.create_all(engine)
    return RagService(
        settings,
        make_session_factory(engine),
        store if store is not None else ChromaStore(settings.chroma_dir),
        llm if llm is not None else get_llm(settings),
        embedder if embedder is not None else get_embedder(settings),
    )
