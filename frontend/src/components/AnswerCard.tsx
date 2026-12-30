import type { Answer } from "../types";
import { NODE_LABEL, seconds, splitCitations } from "../utils";

const BAD_NODES = new Set(["rewrite_query", "abstain"]);

export function AnswerCard({ a }: { a: Answer }) {
  return (
    <div className="stack answer-card">
      <section className="card">
        <div className="row badges">
          {a.abstained ? (
            <span className="badge warn">Not in knowledge base</span>
          ) : a.retrieval_used ? (
            <span className={`badge ${a.grounded ? "good" : "bad"}`}>
              {a.grounded ? "Grounded in sources" : "Not verified"}
            </span>
          ) : (
            <span className="badge info">Answered without retrieval</span>
          )}
          <span className="badge muted">
            {a.iterations} {a.iterations === 1 ? "pass" : "passes"}
          </span>
          <span className="badge muted">{seconds(a.duration_ms)}</span>
        </div>
        <p className="answer-text" data-testid="answer">
          {splitCitations(a.answer).map((p, i) =>
            p.kind === "cite" ? (
              <a key={i} className="cite" href={`#src-${a.id}-${p.value}`} title={`Source ${p.value}`}>
                {p.value}
              </a>
            ) : (
              <span key={i}>{p.value}</span>
            ),
          )}
        </p>
        {a.queries.length > 1 && (
          <p className="muted small queries">
            Searched: {a.queries.map((q, i) => (
              <code key={i}>{q}</code>
            ))}
          </p>
        )}
      </section>

      <div className="two">
        <section className="card">
          <h3>Reasoning trace</h3>
          <ol className="timeline">
            {a.trace.map((t, i) => (
              <li key={i} className={BAD_NODES.has(t.node) ? "tl warn" : "tl"}>
                <span className="tl-node">{NODE_LABEL[t.node] ?? t.node}</span>
                <span className="tl-sum">{t.summary}</span>
              </li>
            ))}
          </ol>
        </section>
        <section className="card">
          <h3>Sources</h3>
          {a.sources.length === 0 ? (
            <p className="muted">No documents were used.</p>
          ) : (
            <div className="stack">
              {a.sources.map((s) => (
                <div key={s.n} id={`src-${a.id}-${s.n}`} className="source">
                  <div className="row between">
                    <strong>
                      <span className="cite static">{s.n}</span> {s.filename}
                    </strong>
                    <span className="muted small">
                      chunk {s.chunk} · sim {s.score.toFixed(2)}
                      {s.rerank != null && ` · rerank ${s.rerank.toFixed(1)}`}
                    </span>
                  </div>
                  <p className="muted small snippet">{s.text}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
