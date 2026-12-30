export type Route = { name: "ask" | "knowledge" | "history" };
export function parseRoute(hash: string): Route {
  const n = hash.replace(/^#\/?/, "");
  return { name: (["knowledge", "history"].includes(n) ? n : "ask") as Route["name"] };
}
export const NODE_LABEL: Record<string, string> = {
  route: "Route",
  direct_answer: "Direct answer",
  retrieve: "Retrieve",
  rerank: "Rerank",
  grade_docs: "Grade documents",
  rewrite_query: "Rewrite query",
  generate: "Generate",
  check_answer: "Check answer",
  abstain: "Abstain",
};
/** Splits "text [1][2] more" into text and citation parts for rendering. */
export function splitCitations(text: string): { kind: "text" | "cite"; value: string }[] {
  return text
    .split(/(\[\d+\])/g)
    .filter(Boolean)
    .map((p) => (/^\[\d+\]$/.test(p) ? { kind: "cite", value: p.slice(1, -1) } : { kind: "text", value: p }));
}
export const seconds = (ms: number): string => `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)}s`;
