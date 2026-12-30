"""Reranking of vector-search candidates: LLM scorer, offline lexical scorer, or none."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_rag import prompts
from agentic_rag.embeddings import content_words
from agentic_rag.schemas import RerankScores
from agentic_rag.vectorstore import Hit

log = logging.getLogger(__name__)


def lexical_score(query: str, text: str) -> float:
    """0-10: share of the query's content words present in the passage."""
    q = set(content_words(query))
    if not q:
        return 0.0
    return round(10 * len(q & set(content_words(text))) / len(q), 2)


def rerank(query: str, hits: list[Hit], mode: str, top_n: int, llm: Any = None) -> list[Hit]:
    if mode == "none" or not hits:
        return hits[:top_n]
    scores: dict[int, float] = {}
    if mode == "llm" and llm is not None:
        try:
            system, user = prompts.rerank(query, hits)
            out: RerankScores = llm.with_structured_output(RerankScores).invoke(
                [SystemMessage(content=system), HumanMessage(content=user)]
            )
            scores = {s.index - 1: s.score for s in out.scores if 1 <= s.index <= len(hits)}
        except Exception as exc:  # reranking is an optimisation: never fail the question
            log.warning("LLM rerank failed (%s); using lexical scores", exc)
    for i, h in enumerate(hits):
        h.rerank = scores.get(i, lexical_score(query, h.text))
    return sorted(hits, key=lambda h: (-(h.rerank or 0), -h.score))[:top_n]
