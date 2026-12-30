import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Doc } from "../types";

export function Knowledge() {
  const [docs, setDocs] = useState<Doc[] | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    api.documents().then(setDocs).catch((e: Error) => setError(e.message));
  }, []);
  useEffect(load, [load]);

  async function upload(file: File | undefined) {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      await api.upload(file);
      load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(d: Doc) {
    if (!window.confirm(`Remove ${d.filename} from the knowledge base?`)) return;
    try {
      await api.remove(d.id);
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <div className="stack">
      <div className="row between">
        <h1>Knowledge base</h1>
        <label className="btn primary" aria-busy={busy}>
          {busy ? "Indexing…" : "Upload document"}
          <input ref={input} type="file" hidden accept=".pdf,.md,.txt" onChange={(e) => void upload(e.target.files?.[0])} />
        </label>
      </div>
      <p className="muted">PDF, Markdown or text. Documents are split into chunks, embedded and stored in the vector database.</p>
      {error && <p className="error" role="alert">{error}</p>}
      {docs && docs.length === 0 && (
        <div className="card empty">
          <strong>No documents yet</strong>
          <span className="muted">Upload a file to start asking questions.</span>
        </div>
      )}
      {docs && docs.length > 0 && (
        <section className="card">
          <table className="tx">
            <thead>
              <tr>
                <th>Document</th>
                <th className="num">Chunks</th>
                <th>Added</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.id}>
                  <td>{d.filename}</td>
                  <td className="num">{d.n_chunks}</td>
                  <td className="muted">{new Date(d.created_at).toLocaleDateString()}</td>
                  <td className="num">
                    <button className="btn small danger" onClick={() => void remove(d)}>
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}
