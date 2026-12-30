import { useEffect, useState } from "react";
import { api } from "../api";
import { AnswerCard } from "../components/AnswerCard";
import type { Answer } from "../types";

export function History() {
  const [items, setItems] = useState<Answer[] | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.history().then((h) => { setItems(h); setOpen(h[0]?.id ?? null); }).catch((e: Error) => setError(e.message));
  }, []);

  const sel = items?.find((i) => i.id === open);
  return (
    <div className="stack">
      <h1>History</h1>
      {error && <p className="error" role="alert">{error}</p>}
      {items && items.length === 0 && (
        <div className="card empty">
          <strong>No questions yet</strong>
          <span className="muted">Answers and their reasoning traces are saved here.</span>
        </div>
      )}
      {items && items.length > 0 && (
        <div className="history">
          <ul className="hlist">
            {items.map((i) => (
              <li key={i.id}>
                <button className={i.id === open ? "hitem active" : "hitem"} onClick={() => setOpen(i.id)}>
                  <span>{i.question}</span>
                  <span className="row">
                    {i.abstained ? <span className="badge warn">abstained</span> : !i.retrieval_used ? <span className="badge info">direct</span> : <span className="badge good">grounded</span>}
                    <span className="muted small">{i.iterations} {i.iterations === 1 ? "pass" : "passes"}</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <div>{sel && <AnswerCard a={sel} />}</div>
        </div>
      )}
    </div>
  );
}
