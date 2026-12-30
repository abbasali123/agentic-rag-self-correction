import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { AnswerCard } from "../components/AnswerCard";
import type { Answer } from "../types";

const EXAMPLES = [
  "How much vacation do I get?",
  "What is the meal expense limit while travelling?",
  "How quickly must affected customers be notified of a data breach?",
  "What is the company's policy on pet dragons?",
];

export function Ask() {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const top = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (answer) {
      top.current?.scrollIntoView?.({ block: "nearest" });
    }
  }, [answer]);

  async function ask(text: string) {
    if (!text.trim() || busy) return;
    setBusy(true);
    setError("");
    try {
      setAnswer(await api.ask(text.trim()));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <h1>Ask the knowledge base</h1>
      <p className="muted">
        The agent decides whether to search, grades what it finds, rewrites weak queries, and checks its own answer before
        replying.
      </p>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          void ask(q);
        }}
      >
        <input aria-label="Question" value={q} placeholder="Ask about policies, benefits, processes…" onChange={(e) => setQ(e.target.value)} />
        <button className="btn primary" disabled={busy || !q.trim()}>
          {busy ? "Thinking…" : "Ask"}
        </button>
      </form>
      <div className="suggestions">
        {EXAMPLES.map((e) => (
          <button key={e} className="chip" onClick={() => { setQ(e); void ask(e); }}>
            {e}
          </button>
        ))}
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      <div ref={top} />
      {answer && (
        <>
          <p className="muted">
            <strong>Q:</strong> {answer.question}
          </p>
          <AnswerCard a={answer} />
        </>
      )}
    </div>
  );
}
