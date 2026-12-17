import { baseUrl } from "../config/api";
export const core = baseUrl + "/core/";
export async function request<T>(
  path: string,
  data?: unknown,
  method = data === undefined ? "GET" : "POST",
): Promise<T> {
  const file = data instanceof File;
  const response = await fetch(core + path, {
    method,
    body: file ? data : JSON.stringify(data),
    headers: {
      "Content-Type": file ? "application/octet-stream" : "application/json",
    },
    signal: AbortSignal.timeout(185000),
  });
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
  text: string;
};
export type Dataset = { _id: string; name: string; items: unknown[] };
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
};
export type Row = Answer & {
  number: number;
  question: string;
  expected: string;
  exact?: number;
  recall: number;
  faithfulness: boolean | null;
  spans: unknown[];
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
};
