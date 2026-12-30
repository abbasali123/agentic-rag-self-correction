"""Capture README screenshots of the React app.

    export DEMO_MODE=true DATABASE_URL=sqlite:////tmp/rag-shots.db CHROMA_DIR=/tmp/rag-shots-chroma
    agentic-rag load-samples
    agentic-rag serve &                    # API on :8000
    (cd frontend && npm run dev &)         # UI on :5173
    python scripts/capture_screenshots.py [http://localhost:5173]

Playwright is deliberately not a project dependency: install it somewhere else.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173"
OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)

        def ask(q: str) -> None:
            page.get_by_label("Question").fill(q)
            page.get_by_role("button", name="Ask", exact=True).click()
            page.wait_for_selector("[data-testid=answer]")
            page.wait_for_timeout(500)

        def shot(name: str) -> None:
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            print("saved", name)

        page.goto(f"{BASE}/#/")
        ask("How much vacation do I get?")  # first search misses, the agent rewrites and recovers
        shot("01-self-correction")

        page.reload()
        ask("What is the company's policy on pet dragons?")  # not in the corpus: abstains
        shot("02-abstain")

        page.reload()
        ask("Hello there")
        shot("03-no-retrieval")

        page.evaluate("location.hash = '#/knowledge'")
        page.wait_for_selector("table.tx")
        shot("04-knowledge-base")

        page.evaluate("location.hash = '#/history'")
        page.wait_for_selector(".hitem")
        shot("05-history")
        browser.close()


if __name__ == "__main__":
    main()
