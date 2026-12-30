"""Pydantic models: LLM structured outputs and API payloads."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, Field


# ---------------- LLM structured outputs ----------------
class RouteDecision(BaseModel):
    """Does answering this need the knowledge base?"""

    needs_retrieval: bool
    reason: str = ""


class RerankScore(BaseModel):
    index: int
    score: float = Field(ge=0, le=10)


class RerankScores(BaseModel):
    scores: list[RerankScore]


class DocGrade(BaseModel):
    index: int
    relevant: bool


class DocGrades(BaseModel):
    grades: list[DocGrade]


class Rewrite(BaseModel):
    query: str
    rationale: str = ""


class Draft(BaseModel):
    answer: str


class AnswerCheck(BaseModel):
    """Self-evaluation of a drafted answer against the sources it cites."""

    grounded: bool = Field(description="Every claim is supported by the sources")
    answers_question: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    feedback: str = ""


# ---------------- API payloads ----------------
class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


class Source(BaseModel):
    n: int  # citation number used in the answer, e.g. [1]
    doc_id: int
    filename: str
    chunk: int
    text: str
    score: float
    rerank: float | None = None


class TraceStep(BaseModel):
    node: str
    summary: str
    detail: dict = Field(default_factory=dict)


class AskOut(BaseModel):
    id: int
    question: str
    answer: str
    retrieval_used: bool
    grounded: bool
    abstained: bool
    sources: list[Source]
    queries: list[str]
    trace: list[TraceStep]
    iterations: int
    duration_ms: int
    created_at: dt.datetime


class DocumentOut(BaseModel):
    id: int
    filename: str
    n_chunks: int
    created_at: dt.datetime
