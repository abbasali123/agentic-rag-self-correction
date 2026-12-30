"""Evaluation harness: run labelled questions through the agent and score behaviour.

Cases (data/eval/cases.json) cover three behaviours the agent must get right:
  * answerable questions  -> must answer, cite, and contain the expected facts
  * unanswerable questions -> must abstain instead of guessing
  * chit-chat              -> must skip retrieval
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from agentic_rag.service import RagService


@dataclass
class CaseResult:
    question: str
    kind: str
    passed: bool
    detail: str
    iterations: int


def run_eval(service: RagService, cases: list[dict]) -> dict:
    results: list[CaseResult] = []
    for c in cases:
        out = service.ask(c["question"])
        kind = c["kind"]
        if kind == "answerable":
            text = out.answer.lower()
            missing = [x for x in c["expect"] if x.lower() not in text]
            cited = {s.filename for s in out.sources}
            ok = not out.abstained and not missing and c["source"] in cited
            detail = (
                "ok"
                if ok
                else f"missing={missing} abstained={out.abstained} sources={sorted(cited)}"
            )
        elif kind == "unanswerable":
            ok = out.abstained
            detail = "abstained" if ok else "answered instead of abstaining"
        else:
            ok = not out.retrieval_used
            detail = "skipped retrieval" if ok else "retrieved unnecessarily"
        results.append(CaseResult(c["question"], kind, ok, detail, out.iterations))
    by_kind: dict[str, dict] = {}
    for r in results:
        k = by_kind.setdefault(r.kind, {"passed": 0, "total": 0})
        k["total"] += 1
        k["passed"] += int(r.passed)
    return {
        "passed": sum(r.passed for r in results),
        "total": len(results),
        "by_kind": by_kind,
        "self_corrected": sum(r.iterations > 1 for r in results),
        "cases": [asdict(r) for r in results],
    }


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text())
