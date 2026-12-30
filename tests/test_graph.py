"""Graph behaviour: every branch and every loop bound, driven by a scripted fake model."""

from agentic_rag.graph import ABSTAIN, Pipeline, invalid_citations
from agentic_rag.schemas import (
    AnswerCheck,
    DocGrade,
    DocGrades,
    Draft,
    Rewrite,
    RouteDecision,
)  # fmt: skip
from agentic_rag.vectorstore import MemoryStore
from tests.conftest import SAMPLES, make_settings


class Scripted:
    """Fake chat model: answers each structured-output schema from a queue of values."""

    def __init__(self, **queues):
        self.q = {k: list(v) for k, v in queues.items()}
        self.calls: list[str] = []

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, _messages):
                outer.calls.append(schema.__name__)
                items = outer.q[schema.__name__]
                return items.pop(0) if len(items) > 1 else items[0]

        return _S()


def grades(*relevant):
    return DocGrades(grades=[DocGrade(index=i + 1, relevant=r) for i, r in enumerate(relevant)])


def pipeline(llm, **settings):
    from agentic_rag.embeddings import HashEmbeddings
    from agentic_rag.ingest import split

    store, emb = MemoryStore(), HashEmbeddings()
    for i, p in enumerate(sorted(SAMPLES.glob("*.md"))):
        chunks = split(p.read_text(), 800, 120)
        store.add(i + 1, p.name, chunks, emb.embed_documents(chunks))
    return Pipeline(
        llm, emb, store, make_settings(reranker="none", retrieval_k=4, rerank_top_n=2, **settings)
    )


GOOD = AnswerCheck(grounded=True, answers_question=True)


def nodes(r):
    return [t.node for t in r["trace"]]


def test_skips_retrieval_when_not_needed():
    llm = Scripted(
        RouteDecision=[RouteDecision(needs_retrieval=False, reason="chat")],
        Draft=[Draft(answer="Hi!")],
    )
    r = pipeline(llm).run("hello")
    assert nodes(r) == ["route", "direct_answer"] and not r["retrieval_used"] and r["sources"] == []


def test_happy_path_with_citations():
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(True, False)],
                   Draft=[Draft(answer="18 days a year [1].")], AnswerCheck=[GOOD])  # fmt: skip
    r = pipeline(llm).run("How many PTO days?")
    assert nodes(r) == ["route", "retrieve", "rerank", "grade_docs", "generate", "check_answer"]
    assert r["grounded"] and not r["abstained"] and [s.n for s in r["sources"]] == [1]
    assert r["iterations"] == 1


def test_rewrites_then_succeeds():
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)],
                   DocGrades=[grades(False, False), grades(True, False)],
                   Rewrite=[Rewrite(query="paid time off policy")],
                   Draft=[Draft(answer="18 days [1].")], AnswerCheck=[GOOD])  # fmt: skip
    r = pipeline(llm).run("vacation?")
    assert nodes(r).count("retrieve") == 2 and "rewrite_query" in nodes(r)
    assert (
        r["queries"] == ["vacation?", "paid time off policy"]
        and r["iterations"] == 2
        and not r["abstained"]
    )


def test_abstains_when_rewrites_exhausted():
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(False, False)],
                   Rewrite=[Rewrite(query="try one"), Rewrite(query="try two"), Rewrite(query="try three")])  # fmt: skip
    r = pipeline(llm, max_rewrites=2).run("dragons?")
    assert r["abstained"] and r["answer"] == ABSTAIN and r["sources"] == []
    assert nodes(r).count("retrieve") == 3  # original + 2 rewrites, never more
    assert "Draft" not in llm.calls


def test_abstains_when_rewrite_repeats_query():
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(False)],
                   Rewrite=[Rewrite(query="Dragons?")])  # fmt: skip
    r = pipeline(llm, max_rewrites=5).run("dragons?")
    assert r["abstained"] and nodes(r).count("retrieve") == 1


def test_regenerates_when_not_grounded_then_passes():
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(True)],
                   Draft=[Draft(answer="30 days [1]."), Draft(answer="18 days [1].")],
                   AnswerCheck=[AnswerCheck(grounded=False, answers_question=True, unsupported_claims=["30 days"]), GOOD])  # fmt: skip
    r = pipeline(llm).run("How many PTO days?")
    assert nodes(r).count("generate") == 2 and r["answer"] == "18 days [1]." and r["grounded"]
    assert r["iterations"] == 2


def test_abstains_when_still_ungrounded_after_regeneration_budget():
    bad = AnswerCheck(grounded=False, answers_question=True, feedback="no")
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(True)],
                   Draft=[Draft(answer="made up [1].")], AnswerCheck=[bad])  # fmt: skip
    r = pipeline(llm, max_regenerations=1, max_rewrites=0).run("q")
    assert nodes(r).count("generate") == 2 and r["abstained"]


def test_off_topic_answer_triggers_rewrite():
    off = AnswerCheck(grounded=True, answers_question=False)
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(True)],
                   Rewrite=[Rewrite(query="better query")], Draft=[Draft(answer="x [1]."), Draft(answer="y [1].")],
                   AnswerCheck=[off, GOOD])  # fmt: skip
    r = pipeline(llm).run("q")
    assert "rewrite_query" in nodes(r) and r["queries"][-1] == "better query" and not r["abstained"]


def test_fabricated_citation_is_never_grounded():
    assert invalid_citations("see [1] and [7]", 2) == [7]
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(True)],
                   Draft=[Draft(answer="Fact [9]."), Draft(answer="Fact [1].")], AnswerCheck=[GOOD])  # fmt: skip
    r = pipeline(llm).run("q")
    assert r["answer"] == "Fact [1]." and nodes(r).count("generate") == 2


def test_uncited_answer_is_rejected():
    llm = Scripted(RouteDecision=[RouteDecision(needs_retrieval=True)], DocGrades=[grades(True)],
                   Draft=[Draft(answer="No citation."), Draft(answer="Cited [1].")], AnswerCheck=[GOOD])  # fmt: skip
    assert pipeline(llm).run("q")["answer"] == "Cited [1]."


def test_empty_knowledge_base_abstains():
    from agentic_rag.embeddings import HashEmbeddings

    llm = Scripted(
        RouteDecision=[RouteDecision(needs_retrieval=True)], Rewrite=[Rewrite(query="other")]
    )
    p = Pipeline(llm, HashEmbeddings(), MemoryStore(), make_settings(reranker="none"))
    assert p.run("anything")["abstained"]
