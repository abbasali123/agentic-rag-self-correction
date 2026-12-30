"""Offline stand-in model: deterministic router, reranker, grader, rewriter, generator and checker.

It lets the whole self-correcting loop run with no API key. Grading is lexical, generation is
extractive (it quotes the best sentences with citations). It is not a model of LLM quality.
"""

from __future__ import annotations

import re
from typing import Any

from agentic_rag.embeddings import content_words
from agentic_rag.schemas import (
    AnswerCheck,
    DocGrade,
    DocGrades,
    Draft,
    RerankScore,
    RerankScores,
    Rewrite,
    RouteDecision,
)

SYNONYMS = {
    "vacation": "paid time off PTO",
    "vacations": "paid time off PTO",
    "holiday": "public holidays",
    "holidays": "public holidays",
    "wfh": "remote work",
    "boss": "manager",
    "laptop": "equipment laptop",
    "insurance": "health insurance",
    "pension": "401(k) retirement",
    "maternity": "parental leave",
    "paternity": "parental leave",
    "hack": "security incident",
    "breach": "security incident",
    "reimbursement": "expense reimbursed",
    "training": "training course",
}
CHITCHAT = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|bye|who are you|what can you do)\b"
    r"|\b\d+\s*[-+*/x]\s*\d+\b",
    re.I,
)
PASSAGE = re.compile(r"^\[(\d+)\] \((.*?)\) (.*?)(?=^\[\d+\] \(|\Z)", re.S | re.M)


def _text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    return "\n".join(str(getattr(m, "content", m)) for m in messages)


def _tag(text: str, tag: str) -> str:
    end = text.rfind(f"</{tag}>")
    start = text.rfind(f"<{tag}>", 0, end if end >= 0 else None)
    return "" if start < 0 or end < 0 else text[start + len(tag) + 2 : end].strip("\n")


def _passages(text: str) -> list[tuple[int, str, str]]:
    return [(int(n), f, t.strip()) for n, f, t in PASSAGE.findall(_tag(text, "passages") + "\n")]


def _overlap(question: str, passage: str) -> tuple[int, float]:
    q = set(content_words(question))
    hit = len(q & set(content_words(passage)))
    return hit, (hit / len(q) if q else 0.0)


class _Structured:
    def __init__(self, schema: type) -> None:
        self.schema = schema

    def invoke(self, messages: Any, *_: Any, **__: Any) -> Any:
        text = _text(messages)
        q = _tag(text, "query") or _tag(text, "question")
        s = self.schema
        if s is RouteDecision:
            chat = bool(CHITCHAT.search(q))
            return RouteDecision(
                needs_retrieval=not chat,
                reason="chit-chat or arithmetic"
                if chat
                else "the question depends on company documents",
            )
        if s is RerankScores:
            return RerankScores(
                scores=[
                    RerankScore(index=n, score=round(10 * _overlap(q, t)[1], 1))
                    for n, _, t in _passages(text)
                ]
            )
        if s is DocGrades:
            return DocGrades(
                grades=[
                    DocGrade(
                        index=n, relevant=(lambda o: o[0] >= 1 and o[1] >= 0.6)(_overlap(q, t))
                    )
                    for n, _, t in _passages(text)
                ]
            )
        if s is Rewrite:
            return self._rewrite(q)
        if s is AnswerCheck:
            return self._check(q, _tag(text, "answer"), _passages(text))
        if "ROLE: DIRECT" in text:
            return Draft(
                answer="Hello! I answer questions about the documents in the knowledge base. Ask me about policies, benefits or processes."
            )
        return self._generate(q, _passages(text))

    @staticmethod
    def _rewrite(q: str) -> Rewrite:
        out = []
        for w in q.split():
            key = re.sub(r"[^a-z]", "", w.lower())
            out.append(SYNONYMS.get(key, w))
        new = " ".join(out)
        return Rewrite(
            query=new,
            rationale="Replaced informal terms with the vocabulary used in policy documents."
            if new != q
            else "No better phrasing found.",
        )

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\s+-\s+|\n+", re.sub(r"#+ [^\n]*\n", "", text))
            if len(s.strip()) > 20
        ]

    def _generate(self, q: str, passages: list[tuple[int, str, str]]) -> Draft:
        scored = []
        for n, _, t in passages:
            for sent in self._sentences(t):
                hit, frac = _overlap(q, sent)
                if hit:
                    scored.append((frac, hit, n, sent))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        picked, seen = [], set()
        best = scored[0][0] if scored else 0
        for frac, _, n, sent in scored:
            if sent not in seen and frac >= 0.75 * best:
                picked.append(f"{sent.lstrip('-* ').rstrip('.')}. [{n}]")
                seen.add(sent)
            if len(picked) == 2:
                break
        if not picked:
            return Draft(answer="The passages do not contain this information.")
        return Draft(answer=" ".join(picked))

    @staticmethod
    def _check(q: str, answer: str, passages: list[tuple[int, str, str]]) -> AnswerCheck:
        corpus = set(content_words(" ".join(t for _, _, t in passages)))
        words = content_words(re.sub(r"\[\d+\]", "", answer))
        support = sum(w in corpus for w in words) / len(words) if words else 0.0
        answers = _overlap(q, answer)[0] >= 1 or "do not contain" in answer
        return AnswerCheck(grounded=support >= 0.85, answers_question=answers,
                           unsupported_claims=[] if support >= 0.85 else [answer[:120]],
                           feedback="" if support >= 0.85 else "Remove claims not found in the passages.")  # fmt: skip


class DemoLLM:
    def with_structured_output(self, schema: type, **_: Any) -> _Structured:
        return _Structured(schema)
