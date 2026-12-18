import { useEffect, useRef, useState } from "react";
import {
  Sparkles,
  Scale,
  SlidersHorizontal,
  Play,
  Eye,
  Award,
  AlertTriangle,
  XCircle,
  ShieldAlert,
  Trash2,
  Cpu,
  Cloud,
} from "lucide-react";
import {
  type Answer,
  type AutoEvalResult,
  type Client,
  type Doc,
  type LLMProvider,
  type Project,
  type ProvidersResponse,
  type Settings,
} from "../services/core";
import { Controls } from "./Controls";
import { AnswerBox, Evidence, fmt } from "./Results";
import type { ViewerTarget } from "./DocumentViewer";

export type QueryMode = "quick" | "auto" | "advanced";

export function SmartWorkspace({
  project,
  docs,
  api,
  act,
  config,
  setConfig,
  initialMode = "auto",
  onOpenViewer,
}: {
  project: Project;
  docs: Doc[];
  api: Client;
  act: (work: () => Promise<void>, success?: string) => Promise<void>;
  config: Settings;
  setConfig: (c: Settings) => void;
  initialMode?: QueryMode;
  onOpenViewer: (target: ViewerTarget) => void;
}) {
  void act;
  const [mode, setMode] = useState<QueryMode>(initialMode);
  const [question, setQuestion] = useState("");
  const [selected, select] = useState<string[]>([]);
  const [answer, setAnswer] = useState<Answer>();
  const [autoResult, setAutoResult] = useState<AutoEvalResult>();
  const [autoHistory, setAutoHistory] = useState<AutoEvalResult[]>([]);
  const [inspectMethod, setInspectMethod] = useState<string>("hybrid");

  const [providerInfo, setProviderInfo] = useState<ProvidersResponse>();
  const [provider, setProvider] = useState<LLMProvider>("ollama");
  const [ollamaModel, setOllamaModel] = useState("qwen2.5:3b");
  const [groqModel, setGroqModel] = useState("openai/gpt-oss-120b");
  const [cloudConsent, setCloudConsent] = useState(false);
  const providerTouchedRef = useRef(false);

  const [running, setRunning] = useState(false);
  const [stageText, setStageText] = useState("");
  const [runError, setRunError] = useState("");
  const [runStatus, setRunStatus] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const stageTimersRef = useRef<number[]>([]);

  const docIds = selected.length ? selected : undefined;
  const activeModel = provider === "groq" ? groqModel : ollamaModel;
  const groqConfigured = providerInfo?.providers?.groq?.configured ?? false;
  const ollamaAvailable = providerInfo?.providers?.ollama?.available;

  useEffect(() => {
    let active = true;
    setAutoResult(undefined);
    setAnswer(undefined);
    setRunError("");
    setRunStatus("");

    api<ProvidersResponse>("providers")
      .then((res) => {
        if (!active || !res || !("providers" in res)) return;
        setProviderInfo(res);
        if (!providerTouchedRef.current) {
          setProvider(res.default_provider || "ollama");
        }
        if (res.providers.ollama?.default_model) {
          setOllamaModel(res.providers.ollama.default_model);
        }
        if (res.providers.groq?.default_model) {
          setGroqModel(res.providers.groq.default_model);
        }
      })
      .catch(() => {});

    api<AutoEvalResult[]>("auto-evaluations")
      .then((rows) => {
        if (!active || !Array.isArray(rows) || !rows.length) return;
        setAutoHistory(rows);
        if (initialMode === "auto") {
          setAutoResult((prev) => prev ?? rows[0]);
          const rec = rows[0].recommendation?.recommended_method;
          if (rec) setInspectMethod(rec);
        }
      })
      .catch(() => {});

    return () => {
      active = false;
      abortRef.current?.abort();
      clearTimers();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project._id]);

  function clearTimers() {
    stageTimersRef.current.forEach((id) => window.clearTimeout(id));
    stageTimersRef.current = [];
  }

  function cancelRun() {
    abortRef.current?.abort();
    abortRef.current = null;
    clearTimers();
    setRunning(false);
    setStageText("");
    setRunStatus("Evaluation cancelled.");
  }

  function ensureCloudReady(): boolean {
    if (provider !== "groq") return true;
    if (!cloudConsent) {
      setRunError(
        "Confirm explicit cloud-processing consent before sending excerpts to Groq Cloud, or select Local Ollama.",
      );
      return false;
    }
    if (providerInfo && !providerInfo.providers.groq.configured) {
      setRunError(
        "GROQ_API_KEY is not configured on the server. Add it to .env or switch to Local Ollama.",
      );
      return false;
    }
    return true;
  }

  async function executeAutoEvaluate(
    overrideProvider?: LLMProvider,
    bypassCache = false,
  ) {
    const useProvider = overrideProvider ?? provider;
    const useModel = useProvider === "groq" ? groqModel : ollamaModel;
    if (useProvider === "groq" && !ensureCloudReady()) return;

    clearTimers();
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setRunning(true);
    setRunError("");
    setRunStatus("");
    setStageText("Stage 1/3 · Discovering provisional reference evidence…");
    stageTimersRef.current.push(
      window.setTimeout(
        () =>
          setStageText(
            "Stage 2/3 · Running Dense, BM25 & Hybrid candidate generation…",
          ),
        1600,
      ),
      window.setTimeout(
        () =>
          setStageText(
            "Stage 3/3 · Assessing evidence support & building comparison…",
          ),
        4200,
      ),
    );

    try {
      const res = await api<AutoEvalResult>(
        "auto-evaluate",
        {
          question,
          documents: docIds,
          provider: useProvider,
          model: useModel,
          cloud_consent: useProvider === "groq" ? cloudConsent : false,
          bypass_cache: bypassCache,
        },
        "POST",
        controller.signal,
      );
      setAutoResult(res);
      setAutoHistory((prev) => [
        res,
        ...prev.filter((item) => !res._id || item._id !== res._id),
      ]);
      const winner =
        res.recommendation?.recommended_method ??
        res.recommendation?.tied_methods?.[0];
      if (winner) setInspectMethod(winner);
      setRunStatus(
        res.cached
          ? "Loaded cached comparison (0 extra API calls)"
          : "Auto evaluation complete",
      );
    } catch (e) {
      if (controller.signal.aborted) {
        setRunStatus("Evaluation cancelled.");
      } else {
        setRunError(e instanceof Error ? e.message : "Auto evaluation failed");
      }
    } finally {
      clearTimers();
      if (abortRef.current === controller) abortRef.current = null;
      setRunning(false);
      setStageText("");
    }
  }

  async function executeQuickAnswer() {
    if (!ensureCloudReady()) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setRunError("");
    setRunStatus("");
    setStageText("Routing question & retrieving evidence…");
    try {
      setAnswer(undefined);
      const res = await api<Answer>(
        "smart-ask",
        {
          question,
          documents: docIds,
          provider,
          model: activeModel,
          cloud_consent: provider === "groq" ? cloudConsent : false,
        },
        "POST",
        controller.signal,
      );
      setAnswer(res);
      setRunStatus("Answer ready");
    } catch (e) {
      if (controller.signal.aborted) {
        setRunStatus("Query cancelled.");
      } else {
        setRunError(e instanceof Error ? e.message : "Query failed");
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setRunning(false);
      setStageText("");
    }
  }

  async function executeAdvanced() {
    const usesGroq = config.generation.startsWith("openai/");
    if (usesGroq && !cloudConsent) {
      setRunError(
        "Confirm explicit cloud-processing consent to run an OpenAI OSS model via Groq Cloud.",
      );
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setRunning(true);
    setRunError("");
    setRunStatus("");
    setStageText("Running manual configuration…");
    try {
      setAnswer(undefined);
      const res = await api<Answer>(
        "ask",
        {
          question,
          config: {
            ...config,
            provider: usesGroq ? "groq" : config.provider,
            cloud_consent: usesGroq ? cloudConsent : false,
          },
          documents: docIds,
        },
        "POST",
        controller.signal,
      );
      setAnswer(res);
      setRunStatus("Query complete");
    } catch (e) {
      if (controller.signal.aborted) {
        setRunStatus("Query cancelled.");
      } else {
        setRunError(e instanceof Error ? e.message : "Request failed");
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setRunning(false);
      setStageText("");
    }
  }

  async function deleteHistoryItem(id: string) {
    try {
      await api(`auto-evaluations/${id}`, undefined, "DELETE");
      setAutoHistory((prev) => prev.filter((r) => r._id !== id));
      if (autoResult?._id === id) setAutoResult(undefined);
    } catch (e) {
      setRunError(e instanceof Error ? e.message : "Delete failed");
    }
  }

  const autoCharts = autoResult
    ? [
        {
          title: "Evidence & Support (Provisional)",
          items: [
            ["Evidence relevance", "estimated_evidence_relevance"],
            ["Pseudo-coverage", "estimated_retrieval_coverage"],
            ["Citation validity", "citation_validity"],
            ["Claim support", "claim_support"],
            ["Answer relevance", "answer_relevance"],
            ["Completeness", "answer_completeness"],
          ] as const,
          ceiling: 1,
        },
        {
          title: "Stage Latency (ms)",
          items: [
            ["Median retrieval", "median_retrieval_ms"],
            ["Generation", "generation_ms"],
            ["Total", "total_ms"],
          ] as const,
          ceiling: Math.max(
            1,
            ...autoResult.candidates.flatMap((c) => [
              c.assessment.median_retrieval_ms ?? c.assessment.retrieval_ms ?? 0,
              c.assessment.generation_ms ?? 0,
              c.assessment.total_ms ?? 0,
            ]),
          ),
        },
      ]
    : [];

  const inspectedCandidate =
    autoResult?.candidates.find((c) => c.method === inspectMethod) ??
    autoResult?.candidates[0];

  const primaryMethod =
    autoResult?.recommendation?.recommended_method ??
    autoResult?.recommendation?.tied_methods?.[0] ??
    null;
  const bestCandidate =
    (primaryMethod
      ? autoResult?.candidates.find((c) => c.method === primaryMethod)
      : undefined) ?? autoResult?.candidates[0];

  const ollamaChoices = providerInfo?.providers?.ollama?.models ?? [
    "qwen2.5:3b",
    "qwen3:4b",
    "qwen2.5:1.5b",
  ];
  const groqChoices = providerInfo?.providers?.groq?.models ?? [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
  ];

  const showQuotaFallback =
    Boolean(autoResult?.quota_exhausted) ||
    /quota|rate limit|429/i.test(runError);

  return (
    <>
      <div className="tools mode-bar" role="tablist" aria-label="Workspace mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === "auto"}
          className={mode === "auto" ? "primary" : ""}
          onClick={() => setMode("auto")}
        >
          <Scale />
          Auto Evaluate
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "quick"}
          className={mode === "quick" ? "primary" : ""}
          onClick={() => setMode("quick")}
        >
          <Sparkles />
          Quick Answer
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "advanced"}
          className={mode === "advanced" ? "primary" : ""}
          onClick={() => setMode("advanced")}
        >
          <SlidersHorizontal />
          Advanced
        </button>
      </div>

      {runError && (
        <div role="alert" className="row">
          <span>{runError}</span>
          {showQuotaFallback && provider === "groq" && question.trim() && (
            <button
              type="button"
              onClick={() => {
                setProvider("ollama");
                setRunError("");
                executeAutoEvaluate("ollama");
              }}
            >
              Switch to Local Ollama & Retry
            </button>
          )}
        </div>
      )}
      {(running || runStatus) && (
        <p role="status" className="notice">
          {running ? stageText || "Working…" : runStatus}
        </p>
      )}

      <div className="split">
        <section className="panel">
          <h2>
            {mode === "auto"
              ? "Automatic multi-strategy evaluation"
              : mode === "quick"
                ? "Ask anything about your documents"
                : "Query setup"}
          </h2>
          <p>
            {mode === "auto"
              ? "Automatically runs Dense, BM25, and Hybrid retrieval on your question, evaluates answers and source support, and displays side-by-side comparisons."
              : mode === "quick"
                ? "Automatically routes factual, comparative, explanation, and whole-document summary questions using adaptive chunking and hybrid search."
                : "Configure embedding model, chunking, retrieval method, Top K, and generation model manually."}
          </p>

          {mode !== "advanced" && (
            <div className="provider-box">
              <div className="row">
                <strong>LLM Provider</strong>
                <div className="tools">
                  <button
                    type="button"
                    aria-pressed={provider === "ollama"}
                    className={provider === "ollama" ? "primary" : ""}
                    onClick={() => {
                      providerTouchedRef.current = true;
                      setProvider("ollama");
                      setRunError("");
                    }}
                  >
                    <Cpu />
                    Local Ollama
                  </button>
                  <button
                    type="button"
                    aria-pressed={provider === "groq"}
                    className={provider === "groq" ? "primary" : ""}
                    onClick={() => {
                      providerTouchedRef.current = true;
                      setProvider("groq");
                      setRunError("");
                    }}
                  >
                    <Cloud />
                    Groq Cloud
                  </button>
                </div>
              </div>

              {provider === "ollama" ? (
                <div className="tools">
                  <label>
                    Local Ollama Model (documents stay private & local)
                    <select
                      aria-label="Ollama model"
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                    >
                      {ollamaChoices.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </label>
                  {ollamaAvailable === false && (
                    <span className="pill warn">Host Ollama offline</span>
                  )}
                </div>
              ) : (
                <>
                  <div className="tools">
                    <label>
                      Groq Cloud Model
                      <select
                        aria-label="Groq model"
                        value={groqModel}
                        onChange={(e) => setGroqModel(e.target.value)}
                      >
                        {groqChoices.map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </label>
                    <span
                      className={`pill ${groqConfigured ? "good" : "warn"}`}
                    >
                      {groqConfigured
                        ? "Server API key configured"
                        : "GROQ_API_KEY not set"}
                    </span>
                  </div>
                  <div className="consent-box">
                    <div className="row">
                      <strong>
                        <ShieldAlert /> External Cloud Processing Consent
                      </strong>
                    </div>
                    <small>
                      Using Groq Cloud transmits ONLY selected document excerpts
                      and your question to an external API ({groqModel}). Full
                      private documents are never uploaded, and Local Ollama
                      never sends data outside your machine.
                    </small>
                    <label className="inline">
                      <input
                        type="checkbox"
                        checked={cloudConsent}
                        onChange={(e) => {
                          setCloudConsent(e.target.checked);
                          if (e.target.checked) setRunError("");
                        }}
                      />
                      I consent to sending selected excerpts and my question to
                      Groq Cloud
                    </label>
                  </div>
                </>
              )}
            </div>
          )}

          <label>
            Question
            <textarea
              rows={3}
              value={question}
              onChange={(e) => {
                setQuestion(e.target.value);
                setAnswer(undefined);
                setRunError("");
              }}
              placeholder="Ask a factual question, request a document summary, or compare concepts…"
            />
          </label>

          <details>
            <summary>
              {project.name} · {selected.length || "All"} documents (
              {docs.length} uploaded)
            </summary>
            {docs.map((d) => (
              <label key={d._id} className="inline">
                <input
                  type="checkbox"
                  checked={selected.includes(d._id)}
                  onChange={(e) => {
                    select(
                      e.target.checked
                        ? [...selected, d._id]
                        : selected.filter((id) => id !== d._id),
                    );
                    setAnswer(undefined);
                  }}
                />
                {d.name}
              </label>
            ))}
          </details>

          {mode === "advanced" && (
            <>
              <Controls
                value={config}
                set={(c) => {
                  setConfig(c);
                  setAnswer(undefined);
                }}
              />
              {config.generation.startsWith("openai/") && (
                <div className="consent-box">
                  <small>
                    Selected model uses Groq Cloud API. Excerpts will be sent
                    externally when submitted.
                  </small>
                  <label className="inline">
                    <input
                      type="checkbox"
                      checked={cloudConsent}
                      onChange={(e) => setCloudConsent(e.target.checked)}
                    />
                    I consent to Groq Cloud processing
                  </label>
                </div>
              )}
            </>
          )}

          <div className="tools">
            {mode === "auto" && (
              <>
                <button
                  type="button"
                  disabled={!question.trim() || running}
                  className="primary"
                  onClick={() => executeAutoEvaluate()}
                >
                  <Scale />
                  Auto Evaluate (Dense · BM25 · Hybrid)
                </button>
                {autoResult && !running && question.trim() && (
                  <button
                    type="button"
                    onClick={() => executeAutoEvaluate(undefined, true)}
                  >
                    Re-run fresh
                  </button>
                )}
              </>
            )}

            {mode === "quick" && (
              <button
                type="button"
                disabled={!question.trim() || running}
                className="primary"
                onClick={executeQuickAnswer}
              >
                <Sparkles />
                Get Quick Answer
              </button>
            )}

            {mode === "advanced" && (
              <button
                type="button"
                disabled={!question.trim() || running}
                className="primary"
                onClick={executeAdvanced}
              >
                <Play />
                Run query
              </button>
            )}

            {running && (
              <button type="button" onClick={cancelRun}>
                <XCircle />
                Cancel
              </button>
            )}
          </div>

          {mode !== "auto" && answer && (
            <AnswerBox
              data={answer}
              prefix="hit"
              onOpenViewer={onOpenViewer}
            />
          )}
        </section>

        <section className="panel">
          <h2>
            {mode === "auto"
              ? "Provisional reference & candidate inspector"
              : "Retrieved passages & exact citations"}
          </h2>
          {mode !== "auto" &&
            (answer ? (
              <Evidence
                data={answer}
                prefix="hit"
                onOpenViewer={onOpenViewer}
              />
            ) : (
              <p>
                Ask a question to inspect ranked passages, page numbers, and
                exact source highlights.
              </p>
            ))}

          {mode === "auto" &&
            (autoResult ? (
              <>
                <div className="output">
                  <div className="row">
                    <h3>Provisional Reference Evidence</h3>
                    <span
                      className={
                        "pill " +
                        (autoResult.reference.status === "sufficient"
                          ? "good"
                          : "warn")
                      }
                    >
                      Provisional · {autoResult.reference.status}
                    </span>
                  </div>
                  <p>{autoResult.reference.note}</p>
                  {autoResult.reference.answer && (
                    <p>
                      <strong>Reference answer:</strong>{" "}
                      {autoResult.reference.answer}
                    </p>
                  )}
                  <small>
                    Broad discovery ({autoResult.reference.queries_used.length}{" "}
                    queries · {autoResult.reference.discovery_ms} ms) — synthetic
                    estimate, not human ground truth.
                  </small>
                </div>

                {inspectedCandidate && (
                  <>
                    <div className="tools">
                      {autoResult.candidates.map((c) => (
                        <button
                          key={c.method}
                          type="button"
                          className={
                            inspectMethod === c.method ? "primary" : ""
                          }
                          onClick={() => setInspectMethod(c.method)}
                        >
                          {c.method.toUpperCase()} evidence
                        </button>
                      ))}
                    </div>
                    <Evidence
                      data={inspectedCandidate.result}
                      prefix={`auto-${inspectedCandidate.method}-`}
                      onOpenViewer={onOpenViewer}
                    />
                  </>
                )}
              </>
            ) : (
              <p>
                Submit any question on the left to automatically run Dense, BM25,
                and Hybrid retrieval, compare candidate answers side by side, and
                inspect exact cited pages.
              </p>
            ))}

          {mode === "auto" && autoHistory.length > 0 && (
            <details>
              <summary>Saved evaluations ({autoHistory.length})</summary>
              {autoHistory.slice(0, 6).map((item, idx) => (
                <div
                  key={item._id ?? `${item.question}-${idx}`}
                  className="row"
                >
                  <button
                    type="button"
                    className="item"
                    onClick={() => {
                      setAutoResult(item);
                      if (item.recommendation?.recommended_method) {
                        setInspectMethod(item.recommendation.recommended_method);
                      }
                    }}
                  >
                    <b>{item.question}</b>
                    <p>
                      {item.provider ?? "ollama"} · {item.model ?? ""} ·{" "}
                      {item.recommendation?.recommended_method
                        ? `Winner: ${item.recommendation.recommended_method.toUpperCase()}`
                        : item.recommendation?.tie
                          ? "Tie"
                          : "Evaluated"}
                    </p>
                  </button>
                  {item._id && (
                    <button
                      type="button"
                      aria-label={`Delete saved evaluation ${item.question}`}
                      onClick={() => deleteHistoryItem(item._id!)}
                    >
                      <Trash2 />
                    </button>
                  )}
                </div>
              ))}
            </details>
          )}
        </section>
      </div>

      {mode === "auto" && autoResult && (
        <>
          {(autoResult.quota_exhausted || autoResult.partial_failure) && (
            <section className="panel">
              <div role="alert" className="row">
                <div>
                  <strong>
                    {autoResult.quota_exhausted
                      ? "Provider quota / rate limit reached"
                      : "Partial candidate failure"}
                  </strong>
                  <p>
                    {autoResult.quota_warning ||
                      "One or more candidates could not complete generation. Completed results remain visible below."}
                  </p>
                </div>
                {autoResult.provider === "groq" && question.trim() && (
                  <button
                    type="button"
                    onClick={() => {
                      setProvider("ollama");
                      executeAutoEvaluate("ollama");
                    }}
                  >
                    Run with Local Ollama instead
                  </button>
                )}
              </div>
            </section>
          )}

          {/* A. Recommended Answer + Citations + E. Rationale */}
          <section className="panel">
            <div className="row">
              <div className="tools">
                {autoResult.recommendation.recommended_method ? (
                  <Award className="good" />
                ) : autoResult.recommendation.tie ? (
                  <Scale className="good" />
                ) : (
                  <AlertTriangle className="warn" />
                )}
                <h2>
                  {autoResult.recommendation.recommended_method
                    ? `Recommended: ${autoResult.recommendation.recommended_method.toUpperCase()}`
                    : autoResult.recommendation.tie
                      ? "Strategies Comparable (Quality Tie)"
                      : "No reliable winner"}
                </h2>
                <span className="pill">Route: {autoResult.route}</span>
                {autoResult.provider && (
                  <span className="pill">
                    {autoResult.provider} · {autoResult.model}
                  </span>
                )}
                {autoResult.cached && <span className="pill good">Cached</span>}
                {autoResult.llm_usage && (
                  <span className="pill">
                    {autoResult.llm_usage.requests} req ·{" "}
                    {autoResult.llm_usage.total_tokens.toLocaleString()} tokens
                  </span>
                )}
                <span className="pill">{autoResult.total_ms} ms total</span>
              </div>
            </div>

            {bestCandidate?.result && (
              <div className="output">
                <div className="row">
                  <strong>
                    Best Supported Answer ({bestCandidate.method.toUpperCase()})
                  </strong>
                  <span
                    className={
                      "pill " +
                      (bestCandidate.result.validation === "verified" ||
                      bestCandidate.result.validation === "synthesized"
                        ? "good"
                        : "warn")
                    }
                  >
                    {bestCandidate.result.validation}
                  </span>
                </div>
                <p>
                  {bestCandidate.result.answer ??
                    bestCandidate.result.warning ??
                    "No supported answer returned."}
                </p>
                {bestCandidate.result.cited_document &&
                  bestCandidate.result.cited_page && (
                    <div className="tools">
                      <code>
                        {bestCandidate.result.cited_document_name} · p.{" "}
                        {bestCandidate.result.cited_page}
                        {bestCandidate.result.cited_sentence
                          ? ` · “${bestCandidate.result.cited_sentence}”`
                          : ""}
                      </code>
                      <button
                        type="button"
                        onClick={() =>
                          onOpenViewer({
                            docId: bestCandidate.result.cited_document!,
                            page: bestCandidate.result.cited_page!,
                            start:
                              bestCandidate.result.sentence_start ??
                              bestCandidate.result.cited_start,
                            end:
                              bestCandidate.result.sentence_end ??
                              bestCandidate.result.cited_end,
                            highlight:
                              bestCandidate.result.cited_sentence ??
                              bestCandidate.result.answer ??
                              "",
                          })
                        }
                      >
                        <Eye />
                        View cited page {bestCandidate.result.cited_page}
                      </button>
                    </div>
                  )}
              </div>
            )}

            <p>{autoResult.recommendation.reason}</p>
            <p>
              <strong>Trade-offs:</strong>{" "}
              {autoResult.recommendation.trade_offs}
            </p>
          </section>

          {/* B. Three Side-by-Side Candidate Answer Cards */}
          <section className="panel">
            <h3>Candidate Answers (Dense vs. BM25 vs. Hybrid)</h3>
            <div className="candidate-grid">
              {autoResult.candidates.map((c) => {
                const r = c.result;
                const a = c.assessment;
                const isWinner =
                  autoResult.recommendation.recommended_method === c.method ||
                  autoResult.recommendation.tied_methods?.includes(c.method);
                return (
                  <article
                    key={c.method}
                    className={`candidate-card${isWinner ? " winner" : ""}`}
                  >
                    <div className="row">
                      <strong>{c.method.toUpperCase()}</strong>
                      <div className="tools">
                        {isWinner && <span className="pill good">Best</span>}
                        <span
                          className={
                            "pill " +
                            (r.validation === "verified" ||
                            r.validation === "synthesized"
                              ? "good"
                              : "warn")
                          }
                        >
                          {r.validation}
                        </span>
                      </div>
                    </div>
                    <p>{r.answer ?? r.warning ?? "No answer produced."}</p>
                    <small>{a.explanation}</small>
                    <div className="tools">
                      <span className="pill">
                        Support:{" "}
                        {a.claim_support == null
                          ? "N/A"
                          : fmt(a.claim_support)}
                      </span>
                      <span className="pill">
                        Cit:{" "}
                        {a.citation_validity == null
                          ? "N/A"
                          : fmt(a.citation_validity)}
                      </span>
                      <span className="pill">
                        {fmt(a.total_ms)} ms{r.cold_start ? " (cold)" : ""}
                      </span>
                    </div>
                    {(r.conflicts?.length ?? 0) > 0 && (
                      <small className="warn">
                        Conflict noted: {r.conflicts!.join("; ")}
                      </small>
                    )}
                    <div className="tools">
                      <button
                        type="button"
                        onClick={() => setInspectMethod(c.method)}
                      >
                        Inspect hits
                      </button>
                      {r.cited_document && r.cited_page && (
                        <button
                          type="button"
                          onClick={() =>
                            onOpenViewer({
                              docId: r.cited_document!,
                              page: r.cited_page!,
                              start: r.sentence_start ?? r.cited_start,
                              end: r.sentence_end ?? r.cited_end,
                              highlight: r.cited_sentence ?? r.answer ?? "",
                            })
                          }
                        >
                          <Eye />
                          Page {r.cited_page}
                        </button>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          </section>

          {/* C. Automatic Comparison Table */}
          <section className="panel">
            <h3>Strategy Comparison Matrix (Provisional Assessment)</h3>
            <p>
              Provisional assessments evaluate automated evidence & claim support
              for exploratory comparison and are kept separate from verified
              benchmark ground-truth metrics. Citation presence alone does not
              prove factual correctness.
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Status</th>
                    <th>Est. Rel.</th>
                    <th>Est. Cov.</th>
                    <th>Ans. Rel.</th>
                    <th>Complete</th>
                    <th>Claim Support</th>
                    <th>Cit. Valid</th>
                    <th>Retrieval ms</th>
                    <th>Gen ms</th>
                    <th>Total ms</th>
                    <th>Ref F1</th>
                  </tr>
                </thead>
                <tbody>
                  {autoResult.candidates.map((c) => {
                    const a = c.assessment;
                    const r = c.result;
                    return (
                      <tr key={c.method}>
                        <td>
                          <strong>{c.method.toUpperCase()}</strong>
                          {r.cold_start ? " (cold)" : " (warm)"}
                        </td>
                        <td>{r.validation}</td>
                        <td>{fmt(a.estimated_evidence_relevance)}</td>
                        <td>{fmt(a.estimated_retrieval_coverage)}</td>
                        <td>{fmt(a.answer_relevance)}</td>
                        <td>{fmt(a.answer_completeness)}</td>
                        <td>{fmt(a.claim_support)}</td>
                        <td>{fmt(a.citation_validity)}</td>
                        <td>{fmt(a.median_retrieval_ms ?? a.retrieval_ms)}</td>
                        <td>{fmt(a.generation_ms)}</td>
                        <td>{fmt(a.total_ms)}</td>
                        <td>{fmt(a.agreement_with_reference)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {autoResult.candidates.map((c) => (
              <details key={c.method}>
                <summary>
                  {c.method.toUpperCase()} · {c.assessment.explanation}
                </summary>
                <p>
                  <strong>Answer:</strong> {c.result.answer ?? "None"}
                </p>
                {c.assessment.unsupported_claims.length > 0 && (
                  <p className="bad">
                    Unsupported claims:{" "}
                    {c.assessment.unsupported_claims.join("; ")}
                  </p>
                )}
                {c.assessment.missing_info.length > 0 && (
                  <p className="warn">
                    Missing info: {c.assessment.missing_info.join("; ")}
                  </p>
                )}
              </details>
            ))}

            {/* F. Unavailable metric explanations */}
            {(autoResult.unavailable_reasons?.length ?? 0) > 0 && (
              <div className="output">
                <strong>Why certain metrics show N/A:</strong>
                <ul>
                  {autoResult.unavailable_reasons!.map((reason, idx) => (
                    <li key={idx}>
                      <small>{reason}</small>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {/* D. Real Comparison Charts */}
          <div className="charts">
            {autoCharts.map((chart) => (
              <section className="panel" key={chart.title}>
                <h3>{chart.title}</h3>
                {chart.items.map(([label, key]) => (
                  <div key={key} className="metric">
                    <span>{label}</span>
                    {autoResult.candidates.map((c, j) => {
                      const val =
                        c.assessment[key as keyof typeof c.assessment];
                      const num = typeof val === "number" ? val : null;
                      return (
                        <div key={c.method} className="bar">
                          <code>{c.method.toUpperCase()}</code>
                          <div>
                            <i
                              style={{
                                width:
                                  num == null
                                    ? "0%"
                                    : `${Math.min(100, (num / chart.ceiling) * 100)}%`,
                                background: [
                                  "var(--purple)",
                                  "var(--cyan)",
                                  "var(--green)",
                                ][j % 3],
                              }}
                            />
                          </div>
                          <b>{num == null ? "N/A" : fmt(num)}</b>
                        </div>
                      );
                    })}
                  </div>
                ))}
              </section>
            ))}
          </div>
        </>
      )}
    </>
  );
}
