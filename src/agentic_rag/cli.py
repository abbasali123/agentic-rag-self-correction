"""CLI: `agentic-rag serve | load-samples | ingest FILE | ask QUESTION | eval | check`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_rag.config import get_settings

SAMPLES = Path("data/samples")
CASES = Path("data/eval/cases.json")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentic-rag", description="Agentic RAG with self-correction")
    sub = p.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sub.add_parser("load-samples", help="index the bundled sample handbook")
    ing = sub.add_parser("ingest", help="index a PDF / Markdown / text file")
    ing.add_argument("file")
    a = sub.add_parser("ask")
    a.add_argument("question")
    ev = sub.add_parser("eval", help="run the labelled evaluation cases")
    ev.add_argument("--cases", default=str(CASES))
    sub.add_parser("check", help="verify configuration and credentials")
    args = p.parse_args(argv)

    settings = get_settings()
    if args.cmd == "check":
        missing = settings.missing_credentials()
        mode = (
            "demo (offline)"
            if settings.demo_mode
            else f"{settings.llm_provider}/{settings.llm_model}"
        )
        print(f"model: {mode}; reranker: {settings.reranker}; vector store: {settings.chroma_dir}")
        if missing:
            print("missing:", ", ".join(missing))
            return 1
        print("configuration ok")
        return 0
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("agentic_rag.api.app:app_factory", factory=True, host=args.host, port=args.port)
        return 0

    from agentic_rag.factory import build_service

    svc = build_service(settings)
    if args.cmd == "load-samples":
        print(f"indexed {svc.load_samples(SAMPLES)} new documents")
    elif args.cmd == "ingest":
        f = Path(args.file)
        doc = svc.add_document(f.name, f.read_bytes())
        print(f"indexed {doc.filename}: {doc.n_chunks} chunks")
    elif args.cmd == "ask":
        out = svc.ask(args.question)
        for t in out.trace:
            print(f"  · {t.node}: {t.summary}")
        print("\n" + out.answer)
        for s in out.sources:
            print(f"  [{s.n}] {s.filename} (chunk {s.chunk})")
    elif args.cmd == "eval":
        from agentic_rag.evaluation import load_cases, run_eval

        r = run_eval(svc, load_cases(Path(args.cases)))
        print(json.dumps({k: v for k, v in r.items() if k != "cases"}, indent=2))
        for c in r["cases"]:
            print(
                ("PASS " if c["passed"] else "FAIL ")
                + f"[{c['kind']}] {c['question']} - {c['detail']}"
            )
        return 0 if r["passed"] == r["total"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
