import { baseUrl } from "../config/api";
export type Project = { _id: string; name: string };
export type Account = { email: string; projects: Project[] };
export const MAX_UPLOAD_BYTES = Number(
  import.meta.env.VITE_MAX_UPLOAD_BYTES ?? 26214400,
);
export const MAX_UPLOAD_MIB = Math.round(MAX_UPLOAD_BYTES / (1024 * 1024));

export function client(project: string) {
  return function call<T>(
    path: string,
    data?: unknown,
    method?: string,
    signal?: AbortSignal,
  ) {
    return request<T>("core/" + path, data, method, project, signal);
  };
}
export type Client = ReturnType<typeof client>;

export async function fetchBlob(project: string, path: string): Promise<string> {
  const response = await fetch(baseUrl + "/core/" + path, {
    credentials: "include",
    headers: { "X-Project-Id": project },
    signal: AbortSignal.timeout(60000),
  });
  if (!response.ok) throw Error("Failed to load resource.");
  return URL.createObjectURL(await response.blob());
}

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

function buildAbortSignal(signal?: AbortSignal): AbortSignal {
  const timeout = AbortSignal.timeout(310000);
  if (!signal) return timeout;
  const anyFn = (
    AbortSignal as unknown as { any?: (signals: AbortSignal[]) => AbortSignal }
  ).any;
  if (typeof anyFn === "function") return anyFn([signal, timeout]);
  return signal;
}

export async function request<T>(
  path: string,
  data?: unknown,
  method = data === undefined ? "GET" : "POST",
  project = "",
  signal?: AbortSignal,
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
    signal: buildAbortSignal(signal),
  });
  if (response.status === 401 && project)
    window.dispatchEvent(new Event("expired"));
  const body = await response.json();
  if (!response.ok) throw Error(body.error || "Request failed");
  return body;
}

export type LLMProvider = "ollama" | "groq";

export type ProvidersResponse = {
  default_provider: LLMProvider;
  request_timeout_s: number;
  max_retries: number;
  providers: {
    ollama: {
      id: "ollama";
      label: string;
      description: string;
      local_only: true;
      available: boolean;
      default_model: string;
      models: string[];
    };
    groq: {
      id: "groq";
      label: string;
      description: string;
      local_only: false;
      configured: boolean;
      requires_consent: true;
      default_model: string;
      models: string[];
      verified_models: string[] | null;
      error: string | null;
      limits: {
        max_requests_per_run: number;
        max_tokens_per_run: number;
      };
    };
  };
};

export type LLMUsage = {
  provider: string;
  model: string;
  requests: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  retries: number;
  cache_hits?: number;
  budget_requests?: number | null;
  budget_tokens?: number | null;
  rate_limit?: Record<string, string>;
};

export const defaults = {
  embedding: "sentence-transformers/all-MiniLM-L6-v2",
  strategy: "adaptive",
  size: 380,
  overlap: 60,
  method: "hybrid",
  k: 5,
  generation: "none",
};
export type Settings = typeof defaults & {
  provider?: LLMProvider;
  cloud_consent?: boolean;
};

export type PageMeta = {
  page: number;
  start: number;
  end: number;
  characters: number;
  words: number;
  images: number;
  scanned: boolean;
};

export type DocStats = {
  page_count: number;
  word_count: number;
  line_count: number;
  paragraph_count: number;
  character_count: number;
  scanned_pages: number[];
  needs_ocr: boolean;
  warnings: string[];
};

export type Doc = {
  _id: string;
  name: string;
  kind?: string;
  characters: number;
  bytes: number;
  version: string;
  text: string;
  pages?: PageMeta[];
  stats?: DocStats;
  warnings?: string[];
  index_status?: string;
  index_ms?: number;
  index_error?: string;
};

export type IndexState = {
  status: string;
  chunks?: number;
  index_ms?: number;
  embedding?: string;
  strategy?: string;
  error?: string | null;
};

export type DocumentPageData = {
  document: string;
  name: string;
  kind: string;
  page: number;
  total_pages: number;
  start: number;
  end: number;
  text: string;
  has_pdf: boolean;
  scanned: boolean;
};

export type Span = {
  document: string;
  start: number;
  end: number;
  grade: number;
  page?: number;
};

export type Example = {
  question: string;
  expected: string;
  spans: Span[];
  unanswerable?: boolean;
  category?: string;
};

export type Dataset = {
  _id: string;
  name: string;
  version: string;
  items: Example[];
  synthetic?: boolean;
  provisional_note?: string;
};

export type Hit = {
  name: string;
  document: string;
  text: string;
  paragraph?: string;
  start: number;
  end: number;
  page?: number;
  page_end?: number;
  tokens?: number;
  score?: number;
};

export type Answer = {
  answer: string | null;
  hits: Hit[];
  citation: number | null;
  citations?: number[];
  support?: string | null;
  retrieval_ms: number;
  generation_ms: number | null;
  total_ms: number;
  index_ms?: number;
  chunks: number;
  validation: string;
  context_ids: number[];
  context_bytes: number;
  warning?: string;
  rejected?: string;
  route?: string;
  route_reason?: string;
  analysis_scope?: string;
  scope_detail?: string;
  cited_document?: string | null;
  cited_document_name?: string | null;
  cited_page?: number | null;
  cited_start?: number | null;
  cited_end?: number | null;
  cited_paragraph?: string | null;
  cited_sentence?: string | null;
  sentence_start?: number | null;
  sentence_end?: number | null;
  citation_match?: boolean;
  citation_disclaimer?: string;
  cold_start?: boolean;
  cold_model?: boolean;
  provider?: string;
  model?: string;
  conflicts?: string[];
  llm_usage?: LLMUsage | null;
  error_code?: string;
  quota_exhausted?: boolean;
  retry_after?: number;
};

export type CandidateAssessment = {
  is_provisional: boolean;
  estimated_evidence_relevance: number | null;
  estimated_retrieval_coverage: number | null;
  citation_validity: number | null;
  claim_support: number | null;
  answer_relevance: number | null;
  answer_completeness: number | null;
  agreement_with_reference: number | null;
  pseudo_reference?: Record<string, number> | null;
  unsupported_claims: string[];
  missing_info: string[];
  explanation: string;
  retrieval_ms: number | null;
  median_retrieval_ms?: number | null;
  generation_ms: number | null;
  total_ms: number | null;
  cold_start?: boolean;
};

export type AutoEvalCandidate = {
  method: string;
  config: Settings;
  result: Answer;
  assessment: CandidateAssessment;
};

export type AutoEvalResult = {
  _id?: string;
  created?: string;
  question: string;
  route: string;
  route_reason: string;
  provider?: string;
  model?: string;
  llm_usage?: LLMUsage | null;
  quota_exhausted?: boolean;
  quota_warning?: string | null;
  partial_failure?: boolean;
  unavailable_reasons?: string[];
  cached?: boolean;
  documents?: string[];
  document_names?: string[];
  reference: {
    status: string;
    is_synthetic: boolean;
    answer: string | null;
    relevant_spans: Span[];
    passages: (Hit & { keyword_relevance?: number })[];
    queries_used: string[];
    note: string;
    discovery_ms: number;
  };
  candidates: AutoEvalCandidate[];
  recommendation: {
    status?: string;
    tie?: boolean;
    tied_methods?: string[];
    recommended_method: string | null;
    reason: string;
    trade_offs: string;
  };
  total_ms: number;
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
  synthetic?: boolean;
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
