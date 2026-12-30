import { useCallback, useEffect, useState } from "react";
import { api, getApiKey, setApiKey } from "./api";
import { History } from "./pages/History";
import { Knowledge } from "./pages/Knowledge";
import { Ask } from "./pages/Ask";
import type { AppConfig } from "./types";
import { parseRoute } from "./utils";

const NAV: [string, string, string][] = [
  ["ask", "#/", "Ask"],
  ["knowledge", "#/knowledge", "Knowledge base"],
  ["history", "#/history", "History"],
];

export default function App() {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash));
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [needsKey, setNeedsKey] = useState(false);
  const [key, setKey] = useState(getApiKey());

  useEffect(() => {
    const on = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const load = useCallback(() => {
    api
      .config()
      .then((c) => {
        setConfig(c);
        setNeedsKey(false);
      })
      .catch((e: { status?: number }) => setNeedsKey(e.status === 401));
  }, []);
  useEffect(load, [load]);

  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#/">
          <span className="logo">⟲</span> Agentic RAG
        </a>
        <nav aria-label="Main">
          {NAV.map(([name, href, label]) => (
            <a key={name} href={href} className={route.name === name ? "nav active" : "nav"}>
              {label}
            </a>
          ))}
        </nav>
        <details className="settings">
          <summary>Settings</summary>
          <label htmlFor="apikey">API key</label>
          <input id="apikey" type="password" value={key} placeholder={config?.auth_required ? "required" : "optional"} onChange={(e) => setKey(e.target.value)} />
          <button className="btn small" onClick={() => { setApiKey(key); load(); }}>
            Save
          </button>
          {config && (
            <p className="muted small">
              Retrieve top {config.retrieval_k} → rerank ({config.reranker}) top {config.rerank_top_n}. Up to {config.max_rewrites} rewrites.
            </p>
          )}
        </details>
      </aside>
      <main className="main" key={route.name}>
        {needsKey ? (
          <p className="error">This server requires an API key. Enter it under Settings.</p>
        ) : route.name === "knowledge" ? (
          <Knowledge />
        ) : route.name === "history" ? (
          <History />
        ) : (
          <Ask />
        )}
      </main>
    </div>
  );
}
