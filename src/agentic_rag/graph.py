"""The self-correcting RAG graph (LangGraph).

route -> retrieve -> rerank -> grade -> generate -> check -> END
          ^                      |         ^          |
          |-- rewrite <----------'         '-- regenerate / rewrite
Loops are bounded by ``max_rewrites`` and ``max_regenerations``; when they are exhausted the
agent abstains instead of guessing.
"""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agentic_rag import prompts
from agentic_rag.config import Settings
from agentic_rag.rerank import rerank
from agentic_rag.schemas import (
    AnswerCheck,
    DocGrades,
    Draft,
    Rewrite,
    RouteDecision,
    Source,
    TraceStep,
)
from agentic_rag.vectorstore import Hit, VectorStore

ABSTAIN = (
    "I couldn't find this in the knowledge base, so I won't guess. "
    "Try rephrasing the question or upload the relevant document."
)
CITE = re.compile(r"\[(\d+)\]")


class State(TypedDict, total=False):
    question: str
    query: str
    queries: list[str]
    needs_retrieval: bool
    candidates: list[Hit]
    relevant: list[Hit]
    answer: str
    feedback: str
    rewrites: int
    regens: int
    grounded: bool
    abstained: bool
    last_failure: str
    stalled: bool
    trace: Annotated[list[TraceStep], operator.add]


def step(node: str, summary: str, **detail: Any) -> list[TraceStep]:
    return [TraceStep(node=node, summary=summary, detail=detail)]


def invalid_citations(answer: str, n_sources: int) -> list[int]:
    return sorted({int(n) for n in CITE.findall(answer) if not 1 <= int(n) <= n_sources})


class Pipeline:
    def __init__(
        self, llm: Any, embedder: Any, store: VectorStore, settings: Settings, titles=lambda: []
    ):
        self.llm, self.embedder, self.store, self.s = llm, embedder, store, settings
        self.titles = titles
        self.graph = self._build()

    # ---- helpers
    def _ask(self, schema: type, prompt: tuple[str, str]):
        system, user = prompt
        return self.llm.with_structured_output(schema).invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )

    # ---- nodes
    def route(self, st: State) -> State:
        d: RouteDecision = self._ask(RouteDecision, prompts.route(st["question"], self.titles()))
        # an empty knowledge base can't help, but we still say so honestly via retrieval + abstain
        label = "Needs the knowledge base" if d.needs_retrieval else "Answer directly"
        return {"needs_retrieval": d.needs_retrieval, "query": st["question"],
                "queries": [st["question"]], "rewrites": 0, "regens": 0, "feedback": "",
                "trace": step("route", f"{label}: {d.reason}", needs_retrieval=d.needs_retrieval)}  # fmt: skip

    def direct(self, st: State) -> State:
        out: Draft = self._ask(Draft, prompts.direct(st["question"]))
        return {"answer": out.answer, "grounded": True, "relevant": [],
                "trace": step("direct_answer", "Answered without retrieval")}  # fmt: skip

    def retrieve(self, st: State) -> State:
        vec = self.embedder.embed_query(st["query"])
        hits = self.store.search(vec, self.s.retrieval_k)
        return {"candidates": hits,
                "trace": step("retrieve", f"Found {len(hits)} candidate passages for “{st['query']}”",
                              query=st["query"], top=[{"file": h.filename, "chunk": h.chunk, "score": round(h.score, 3)} for h in hits[:5]])}  # fmt: skip

    def rerank(self, st: State) -> State:
        top = rerank(st["query"], st["candidates"], self.s.reranker, self.s.rerank_top_n, self.llm)
        return {"candidates": top,
                "trace": step("rerank", f"Reranked to the best {len(top)} ({self.s.reranker})",
                              scores=[{"file": h.filename, "chunk": h.chunk, "rerank": h.rerank} for h in top])}  # fmt: skip

    def grade(self, st: State) -> State:
        hits = st["candidates"]
        if not hits:
            return {"relevant": [], "last_failure": "The search returned no passages.",
                    "trace": step("grade_docs", "Nothing to grade: no passages retrieved")}  # fmt: skip
        g: DocGrades = self._ask(DocGrades, prompts.grade(st["question"], hits, st["query"]))
        ok = {x.index for x in g.grades if x.relevant}
        keep = [h for i, h in enumerate(hits, 1) if i in ok]
        failure = "" if keep else "None of the retrieved passages contained the needed facts."
        return {"relevant": keep, "last_failure": failure,
                "trace": step("grade_docs", f"{len(keep)} of {len(hits)} passages are relevant",
                              relevant=[f"{h.filename}#{h.chunk}" for h in keep])}  # fmt: skip

    def rewrite(self, st: State) -> State:
        tried = st["queries"]
        out: Rewrite = self._ask(
            Rewrite, prompts.rewrite(st["question"], tried, st.get("last_failure", ""))
        )
        q = " ".join(out.query.split())
        if not q or q.lower() in {t.lower() for t in tried}:
            return {"stalled": True, "rewrites": self.s.max_rewrites,
                    "trace": step("rewrite_query", "The rewrite repeated an earlier query; stopping")}  # fmt: skip
        return {"query": q, "queries": [*tried, q], "rewrites": st["rewrites"] + 1, "feedback": "", "stalled": False,
                "trace": step("rewrite_query", f"Rewrote the query → “{q}”", rationale=out.rationale)}  # fmt: skip

    def generate(self, st: State) -> State:
        hits = st["relevant"]
        d: Draft = self._ask(
            Draft, prompts.generate(st["question"], hits, st.get("feedback", ""), st["query"])
        )
        retry = bool(st.get("feedback"))
        return {"answer": d.answer, "regens": st["regens"] + (1 if retry else 0),
                "trace": step("generate", "Regenerated with feedback" if retry else "Drafted an answer with citations")}  # fmt: skip

    def check(self, st: State) -> State:
        hits, ans = st["relevant"], st["answer"]
        c: AnswerCheck = self._ask(
            AnswerCheck, prompts.check(st["question"], ans, hits, st["query"])
        )
        bad = invalid_citations(ans, len(hits))
        uncited = not CITE.search(ans) and "couldn't" not in ans.lower()
        grounded = c.grounded and not bad and not uncited
        notes = []
        if bad:
            notes.append(f"Citations {bad} do not exist.")
        if uncited:
            notes.append("The answer has no citations.")
        notes += c.unsupported_claims
        feedback = " ".join([c.feedback, *notes]).strip()
        summary = (
            "Grounded and on-topic"
            if grounded and c.answers_question
            else ("Not grounded in the sources" if not grounded else "Does not answer the question")
        )
        return {"grounded": grounded, "feedback": feedback,
                "last_failure": "" if c.answers_question else "The answer did not address the question.",
                "trace": step("check_answer", summary, grounded=grounded,
                              answers_question=c.answers_question, issues=notes or c.unsupported_claims)}  # fmt: skip

    def abstain(self, st: State) -> State:
        return {"answer": ABSTAIN, "abstained": True, "grounded": True, "relevant": [],
                "trace": step("abstain", "Gave up honestly instead of guessing",
                              queries=st.get("queries", []))}  # fmt: skip

    # ---- routing
    def after_route(self, st: State) -> str:
        return "retrieve" if st["needs_retrieval"] else "direct"

    def after_grade(self, st: State) -> str:
        if st["relevant"]:
            return "generate"
        return "rewrite" if st["rewrites"] < self.s.max_rewrites else "abstain"

    def after_rewrite(self, st: State) -> str:
        return "abstain" if st.get("stalled") else "retrieve"

    def after_check(self, st: State) -> str:
        ok = st["grounded"] and not st.get("last_failure")
        if ok:
            return END
        if not st["grounded"] and st["regens"] < self.s.max_regenerations:
            return "generate"
        if st.get("last_failure") and st["rewrites"] < self.s.max_rewrites:
            return "rewrite"
        return "abstain"

    def _build(self):
        g = StateGraph(State)
        for name, fn in [("route", self.route), ("direct", self.direct), ("retrieve", self.retrieve),
                         ("rerank", self.rerank), ("grade", self.grade), ("rewrite", self.rewrite),
                         ("generate", self.generate), ("check", self.check), ("abstain", self.abstain)]:  # fmt: skip
            g.add_node(name, fn)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self.after_route, ["retrieve", "direct"])
        g.add_edge("direct", END)
        g.add_edge("retrieve", "rerank")
        g.add_edge("rerank", "grade")
        g.add_conditional_edges("grade", self.after_grade, ["generate", "rewrite", "abstain"])
        g.add_conditional_edges("rewrite", self.after_rewrite, ["retrieve", "abstain"])
        g.add_edge("generate", "check")
        g.add_conditional_edges("check", self.after_check, ["generate", "rewrite", "abstain", END])
        g.add_edge("abstain", END)
        return g.compile()

    # ---- entry point
    def run(self, question: str) -> dict:
        final = self.graph.invoke({"question": question, "trace": []}, {"recursion_limit": 40})
        hits: list[Hit] = final.get("relevant") or []
        retrieval_used = bool(final.get("needs_retrieval"))
        cited = {int(n) for n in CITE.findall(final["answer"])}
        sources = [
            Source(n=i, doc_id=h.doc_id, filename=h.filename, chunk=h.chunk, text=h.text,
                   score=round(h.score, 4), rerank=h.rerank)
            for i, h in enumerate(hits, 1)
            if not cited or i in cited
        ]  # fmt: skip
        return {
            "answer": final["answer"],
            "retrieval_used": retrieval_used,
            "grounded": bool(final.get("grounded")),
            "abstained": bool(final.get("abstained")),
            "sources": sources,
            "queries": final.get("queries", []),
            "trace": final["trace"],
            "iterations": len(final.get("queries", [])) + final.get("regens", 0),
        }
