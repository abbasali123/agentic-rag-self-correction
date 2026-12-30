"""Model and embedding factories (provider-agnostic)."""

from __future__ import annotations

from langchain.chat_models import init_chat_model

from agentic_rag.config import Settings


def get_llm(settings: Settings):
    if settings.demo_mode:
        from agentic_rag.demo import DemoLLM

        return DemoLLM()
    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        temperature=settings.llm_temperature,
        max_retries=3,
        timeout=120,
    )


def get_embedder(settings: Settings):
    if settings.demo_mode:
        from agentic_rag.embeddings import HashEmbeddings

        return HashEmbeddings()
    if settings.llm_provider == "google_genai":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.embedding_model)
