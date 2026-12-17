import { baseUrl } from "../config/api";
export type Project = { _id: string; name: string };
export type Account = { email: string; projects: Project[] };
export function client(project: string) {
  return function call<T>(path: string, data?: unknown, method?: string) {
    return request<T>("core/" + path, data, method, project);
  };
}
export type Client = ReturnType<typeof client>;
export async function download(project: string, id: string, kind: string) {
  const response = await fetch(
    baseUrl + "/core/experiments/" + id + "/" + kind,
    { credentials: "include", headers: { "X-Project-Id": project } },
  );
  if (!response.ok) throw Error("Download failed. Check session and project.");
  const href = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = href;
  link.download = "rageval-" + id + "." + kind;
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 5000);
}
export async function request<T>(
  path: string,
  data?: unknown,
  method = data === undefined ? "GET" : "POST",
  project = "",
): Promise<T> {
  const file = data instanceof File;
  const response = await fetch(baseUrl + "/" + path, {
    credentials: "include",
    method,
    body: file ? data : JSON.stringify(data),
    headers: {
      "X-Project-Id": project,
      "Content-Type": file ? "application/octet-stream" : "application/json",
    },
    signal: AbortSignal.timeout(185000),
  });
  if (response.status === 401 && project)
    window.dispatchEvent(new Event("expired"));
  const body = await response.json();
  if (!response.ok) throw Error(body.error || "Request failed");
  return body;
}
export const defaults = {
  embedding: "sentence-transformers/all-MiniLM-L6-v2",
  strategy: "sentence",
  size: 125,
  overlap: 12,
  method: "hybrid",
  k: 3,
  generation: "none",
};
export type Settings = typeof defaults;
export type Doc = {
  _id: string;
  name: string;
  characters: number;
  bytes: number;
  version: string;
  text: string;
};
export type Span = {
  document: string;
  start: number;
  end: number;
  grade: number;
};
export type Example = {
  question: string;
  expected: string;
  spans: Span[];
  unanswerable?: boolean;
};
export type Dataset = {
  _id: string;
  name: string;
  version: string;
  items: Example[];
};
export type Hit = {
  name: string;
  document: string;
  text: string;
  start: number;
  end: number;
  tokens?: number;
  score?: number;
};
export type Answer = {
  answer: string | null;
  hits: Hit[];
  citation: number | null;
  retrieval_ms: number;
  generation_ms: number | null;
  total_ms: number;
  chunks: number;
  validation: string;
  context_ids: number[];
  context_bytes: number;
  warning?: string;
  rejected?: string;
};
export type Row = Answer & {
  number: number;
  question: string;
  expected: string;
  exact?: number;
  recall: number;
  faithfulness: boolean | null;
  spans: Span[];
  abstention?: number | null;
  precision: number;
  ndcg: number;
  mrr: number;
  f1?: number;
};
export type Run = {
  _id: string;
  name: string;
  status: string;
  progress: number;
  total: number;
  config: Settings;
  metrics?: Record<string, number | null>;
  error?: string;
  rows: Row[];
  created: string;
  duration_ms?: number;
  corpus_version: string;
  dataset_version: string;
};
