export interface AppConfig {
  auth_required: boolean;
  retrieval_k: number;
  rerank_top_n: number;
  reranker: string;
  max_rewrites: number;
  max_regenerations: number;
  max_upload_mb: number;
}
export interface Source {
  n: number;
  doc_id: number;
  filename: string;
  chunk: number;
  text: string;
  score: number;
  rerank: number | null;
}
export interface TraceStep {
  node: string;
  summary: string;
  detail: Record<string, unknown>;
}
export interface Answer {
  id: number;
  question: string;
  answer: string;
  retrieval_used: boolean;
  grounded: boolean;
  abstained: boolean;
  sources: Source[];
  queries: string[];
  trace: TraceStep[];
  iterations: number;
  duration_ms: number;
  created_at: string;
}
export interface Doc {
  id: number;
  filename: string;
  n_chunks: number;
  created_at: string;
}
