"""Settings loaded from environment / .env."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "google_genai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    llm_provider: Provider = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None

    database_url: str = "sqlite:///data/rag.db"
    auto_create_tables: bool = True
    chroma_dir: str = "data/chroma"

    # Retrieval and self-correction
    retrieval_k: int = Field(8, ge=1, le=50)  # candidates fetched from the vector store
    rerank_top_n: int = Field(4, ge=1, le=20)  # kept after reranking, then graded
    reranker: Literal["llm", "lexical", "none"] = "llm"
    max_rewrites: int = Field(2, ge=0, le=5)  # query rewrites before giving up
    max_regenerations: int = Field(1, ge=0, le=3)  # answer rewrites after a failed grounding check
    chunk_size: int = Field(800, ge=200, le=4000)
    chunk_overlap: int = Field(120, ge=0, le=500)
    max_upload_mb: int = Field(10, ge=1, le=100)

    api_key: SecretStr | None = None
    cors_origins: str = "http://localhost:5173"

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "agentic-rag-self-correction"

    log_level: str = "INFO"
    demo_mode: bool = False

    @field_validator(
        "openai_api_key", "google_api_key", "api_key", "langsmith_api_key", mode="before"
    )
    @classmethod
    def _blank_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    def missing_credentials(self) -> list[str]:
        missing = []
        if not self.demo_mode:
            if self.llm_provider == "openai" and not self.openai_api_key:
                missing.append("OPENAI_API_KEY")
            if self.llm_provider == "google_genai" and not self.google_api_key:
                missing.append("GOOGLE_API_KEY")
        if self.langsmith_tracing and not self.langsmith_api_key:
            missing.append("LANGSMITH_API_KEY")
        return missing


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_environment(s: Settings) -> None:
    for k, v in {
        "OPENAI_API_KEY": s.openai_api_key,
        "GOOGLE_API_KEY": s.google_api_key,
        "LANGSMITH_API_KEY": s.langsmith_api_key,
    }.items():
        if v is not None:
            os.environ[k] = v.get_secret_value()
    if s.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = s.langsmith_project
