import type { Answer, AppConfig, Doc } from "./types";

const KEY = "rag.apiKey";
export const getApiKey = (): string => localStorage.getItem(KEY) ?? "";
export const setApiKey = (v: string): void => {
  if (v) localStorage.setItem(KEY, v);
  else localStorage.removeItem(KEY);
};

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (!(init.body instanceof FormData)) headers["Content-Type"] = "application/json";
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  const res = await fetch(`/api${path}`, { ...init, headers: { ...headers, ...init.headers } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

export const api = {
  config: () => request<AppConfig>("/config"),
  ask: (question: string) =>
    request<Answer>("/ask", { method: "POST", body: JSON.stringify({ question }) }),
  history: () => request<Answer[]>("/history"),
  documents: () => request<Doc[]>("/documents"),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Doc>("/documents", { method: "POST", body: form });
  },
  remove: (id: number) => request<void>(`/documents/${id}`, { method: "DELETE" }),
};
