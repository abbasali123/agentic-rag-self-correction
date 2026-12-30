import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { splitCitations } from "./utils";

const config = { auth_required: false, retrieval_k: 8, rerank_top_n: 4, reranker: "llm", max_rewrites: 2, max_regenerations: 1, max_upload_mb: 10 };
const answer = {
  id: 1, question: "How much vacation do I get?", answer: "You accrue 18 days per year [1].",
  retrieval_used: true, grounded: true, abstained: false, iterations: 2, duration_ms: 420,
  queries: ["How much vacation do I get?", "How much paid time off PTO do I get?"],
  sources: [{ n: 1, doc_id: 1, filename: "pto-policy.md", chunk: 0, text: "18 days per year", score: 0.71, rerank: 9 }],
  trace: [
    { node: "route", summary: "Needs the knowledge base", detail: {} },
    { node: "rewrite_query", summary: "Rewrote the query", detail: {} },
    { node: "check_answer", summary: "Grounded and on-topic", detail: {} },
  ],
  created_at: "2026-01-05T10:00:00Z",
};

function mockFetch(routes: Record<string, unknown>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    const key = `${init?.method ?? "GET"} ${String(url)}`;
    if (!(key in routes)) return new Response(JSON.stringify({ detail: "nope" }), { status: 404 });
    return new Response(JSON.stringify(routes[key]), { status: 200 });
  });
}

describe("agentic rag UI", () => {
  beforeEach(() => { window.location.hash = "#/"; });
  afterEach(() => vi.restoreAllMocks());

  it("splits citations from text", () => {
    expect(splitCitations("a [1] b [2]")).toEqual([
      { kind: "text", value: "a " }, { kind: "cite", value: "1" },
      { kind: "text", value: " b " }, { kind: "cite", value: "2" },
    ]);
  });

  it("asks a question and shows the answer, citations, trace and sources", async () => {
    const f = mockFetch({ "GET /api/config": config, "POST /api/ask": answer });
    render(<App />);
    await userEvent.type(screen.getByLabelText("Question"), "How much vacation do I get?");
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Grounded in sources")).toBeInTheDocument();
    expect(screen.getByTestId("answer")).toHaveTextContent("You accrue 18 days per year 1.");
    expect(screen.getByText("Rewrite query")).toBeInTheDocument();
    expect(screen.getAllByText(/pto-policy.md/).length).toBeGreaterThan(0);
    const post = f.mock.calls.find(([, i]) => i?.method === "POST");
    expect(JSON.parse(String(post![1]!.body))).toEqual({ question: "How much vacation do I get?" });
  });

  it("shows an abstention clearly", async () => {
    mockFetch({ "GET /api/config": config, "POST /api/ask": { ...answer, abstained: true, answer: "I couldn't find this in the knowledge base.", sources: [], queries: ["q"] } });
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: /pet dragons/ }));
    expect(await screen.findByText("Not in knowledge base")).toBeInTheDocument();
  });

  it("lists documents on the knowledge page and surfaces API errors", async () => {
    window.location.hash = "#/knowledge";
    mockFetch({ "GET /api/config": config, "GET /api/documents": [{ id: 1, filename: "benefits.md", n_chunks: 3, created_at: "2026-01-01T00:00:00Z" }] });
    render(<App />);
    expect(await screen.findByText("benefits.md")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Remove" })).toBeInTheDocument();
  });

  it("asks for an API key when the server requires one", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify({ detail: "Invalid or missing API key" }), { status: 401 }));
    render(<App />);
    await waitFor(() => expect(screen.getByText(/requires an API key/)).toBeInTheDocument());
  });
});
