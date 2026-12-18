import { useEffect, useState, useMemo } from "react";
import { UploadCloud, Search, Play, Trash2, RefreshCw, Eye } from "lucide-react";
import {
  client,
  defaults,
  download,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MIB,
  type Project,
  type Doc,
  type Dataset,
  type Hit,
  type Run,
  type IndexState,
} from "../services/core";
import { Controls } from "../components/Controls";
import {
  Overview,
  Detail,
  Differences,
  RunList,
} from "../components/Results";
import { SmartWorkspace } from "../components/SmartWorkspace";
import { DocumentViewer, type ViewerTarget } from "../components/DocumentViewer";
import { Datasets } from "./Datasets";

const captions: Record<string, string> = {
  Overview: "Project activity and benchmark performance.",
  "Smart Workspace":
    "Ask questions directly, auto-evaluate retrieval strategies, and inspect exact citations.",
  Documents:
    "Upload documents up to 25 MiB for automatic extraction, page mapping, and indexing.",
  "RAG Playground":
    "Configure manual retrieval/generation runs or switch to Quick Answer & Auto Evaluate.",
  "Evaluation Datasets":
    "Auto-generate provisional benchmarks or manage annotated question sets.",
  Experiments: "Run single or 3-strategy benchmarks against your corpus.",
  Compare:
    "Inspect quality and latency on matching dataset and corpus versions.",
  Reports: "Inspect experiment snapshots and download PDF, CSV, or JSON reports.",
  Settings: "Account and local project preferences.",
};

const SAMPLE_CORPUS =
  "Orion observatory opens at 8 AM on weekdays. The last entry is at 4 PM. At weekends Orion observatory opens at 10 AM and closes at 6 PM.\n\n" +
  "The lunar archive occupies room 402 in North Hall. Room 420 in South Hall houses the solar archive.\n\n" +
  "The north shuttle departs from Gate Seven at noon. The south shuttle departs from Gate Eleven at noon.\n\n" +
  "The polar laboratory retains instrument logs for 30 days. The glacier laboratory keeps instrument logs for 90 days.";

export function Workspace({
  page,
  project,
  email,
}: {
  page: string;
  project: Project;
  email: string;
}) {
  const api = useMemo(() => client(project._id), [project]);
  const [config, setConfig] = useState(defaults);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [doc, setDoc] = useState<Doc>();
  const [chunks, setChunks] = useState<Hit[]>([]);
  const [sets, setSets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [ids, setIds] = useState<string[]>([]);
  const [detail, setDetail] = useState<Run>();
  const [comparison, setComparison] = useState<Run[]>([]);
  const [filter, search] = useState("");
  const [type, ext] = useState("");
  const [loaded, ready] = useState(false);
  const [indexState, setIndexState] = useState<IndexState>();
  const [viewer, setViewer] = useState<ViewerTarget>();

  async function act(work: () => Promise<void>, success = "") {
    setBusy(true);
    setMessage("");
    setError("");
    try {
      await work();
      setMessage(success);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }
  async function loadRuns() {
    setRuns(await api("experiments"));
  }
  async function refresh() {
    const [d, s, r, idx] = await Promise.all([
      api<Doc[]>("documents"),
      api<Dataset[]>("datasets"),
      api<Run[]>("experiments"),
      api<IndexState>("index-status").catch(() => ({ status: "idle" })),
    ]);
    setDocs(d);
    setSets(s);
    setRuns(r);
    setIndexState(idx);
    ready(true);
  }
  useEffect(() => {
    void act(refresh);
  }, [api]);
  useEffect(() => {
    setDetail(undefined);
    setError("");
    setMessage("");
  }, [page]);

  const active = runs.some((r) => ["queued", "running"].includes(r.status));
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => {
      loadRuns().catch(() => setError("Polling failed. Refresh to reconnect."));
    }, 1600);
    return () => clearInterval(timer);
  }, [active, api]);

  useEffect(() => {
    if (indexState?.status !== "indexing") return;
    const timer = setInterval(() => {
      api<IndexState>("index-status")
        .then((idx) => {
          setIndexState(idx);
          if (idx.status !== "indexing") {
            void api<Doc[]>("documents").then(setDocs).catch(() => {});
          }
        })
        .catch(() => {});
    }, 1200);
    return () => clearInterval(timer);
  }, [indexState?.status, api]);

  async function show(id: string) {
    setDetail(await api("experiments/" + id));
  }
  function inspect(id: string) {
    void act(async () => {
      await show(id);
      requestAnimationFrame(() =>
        document.getElementById("detail")?.scrollIntoView(),
      );
    });
  }
  function cancelRun(id: string) {
    void act(async () => {
      await api(`experiments/${id}/cancel`, {});
      await loadRuns();
    }, "Cancellation requested");
  }
  function runBatch(datasetId: string) {
    void act(async () => {
      await api("experiments/batch", { dataset: datasetId, config });
      await loadRuns();
      location.hash = "experiments";
    }, "Dense, BM25 & Hybrid runs submitted");
  }
  function trySampleBenchmark() {
    void act(async () => {
      const sampleFile = new File([SAMPLE_CORPUS], "sample-field-guide.txt", {
        type: "text/plain",
      });
      const uploaded = await api<Doc>(
        "documents?name=" + encodeURIComponent(sampleFile.name),
        sampleFile,
      );
      const ds = await api<Dataset>("datasets", {
        name: "Sample Field Guide Benchmark",
        items: [
          {
            question: "When does Orion observatory open on weekdays?",
            expected: "8 AM",
            spans: [{ document: uploaded._id, start: 0, end: 45, grade: 1 }],
          },
          {
            question: "Which room houses the lunar archive?",
            expected: "402",
            spans: [
              { document: uploaded._id, start: 136, end: 185, grade: 1 },
            ],
          },
          {
            question: "How long are glacier instrument records kept?",
            expected: "90 days",
            spans: [
              { document: uploaded._id, start: 400, end: 465, grade: 1 },
            ],
          },
          {
            question: "What is the observatory director's phone number?",
            expected: "Insufficient context",
            unanswerable: true,
            spans: [],
          },
        ],
      });
      await api("experiments/batch", { dataset: ds._id, config });
      await refresh();
    }, "Sample corpus, dataset & 3-strategy benchmark started");
  }
  function upload(f?: File) {
    if (!f || busy) return;
    void act(async () => {
      if (f.size > MAX_UPLOAD_BYTES)
        throw Error(`Maximum upload ${MAX_UPLOAD_MIB} MiB`);
      setDoc(await api("documents?name=" + encodeURIComponent(f.name), f));
      setChunks([]);
      await refresh();
    }, "Document extracted & indexing started");
  }
  const editor = (
    <Controls
      value={config}
      set={(c) => {
        setConfig(c);
        setChunks([]);
      }}
      chunks={page === "Documents"}
    />
  );
  const filtered = docs.filter(
    (d) =>
      d.name.toLowerCase().includes(filter.toLowerCase()) &&
      (!type || d.name.toLowerCase().endsWith(type)),
  );
  return (
    <>
      <div className="row title">
        <div>
          <h1>{page}</h1>
          <p>{captions[page]}</p>
        </div>
        <button onClick={() => act(refresh, "Updated")} disabled={busy}>
          <RefreshCw />
          Refresh
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {(busy || message) && (
        <p role="status" className="notice">
          {busy ? "Working…" : message}
        </p>
      )}
      {indexState?.status === "indexing" && (
        <p role="status" className="notice">
          Indexing corpus automatically in background…
        </p>
      )}
      {indexState?.status === "failed" && indexState.error && (
        <p role="alert">Automatic indexing failed: {indexState.error}</p>
      )}
      {loaded && (
        <fieldset disabled={busy}>
          {page === "Overview" && (
            <Overview
              documents={docs.length}
              datasets={sets.length}
              runs={runs}
              inspect={inspect}
              cancel={cancelRun}
              onTrySample={trySampleBenchmark}
            />
          )}

          {(page === "Smart Workspace" || page === "RAG Playground") && (
            <SmartWorkspace
              key={page}
              project={project}
              docs={docs}
              api={api}
              act={act}
              config={config}
              setConfig={setConfig}
              initialMode={page === "Smart Workspace" ? "auto" : "advanced"}
              onOpenViewer={setViewer}
            />
          )}

          {page === "Documents" && (
            <div className="split">
              <section className="panel">
                <label
                  className="drop"
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    upload(e.dataTransfer.files[0]);
                  }}
                >
                  <UploadCloud />
                  Drop or choose a file
                  <p>PDF, TXT or Markdown · up to {MAX_UPLOAD_MIB} MiB</p>
                  <input
                    aria-label="Upload document"
                    type="file"
                    accept=".pdf,.md,.txt,.markdown"
                    onChange={(e) => {
                      upload(e.target.files?.[0]);
                      e.target.value = "";
                    }}
                  />
                </label>
                {indexState?.status === "ready" && (
                  <p>
                    <span className="pill good">Index ready</span>{" "}
                    {indexState.chunks} chunks ({indexState.strategy} ·{" "}
                    {indexState.index_ms} ms)
                  </p>
                )}
                <div className="tools">
                  <Search />
                  <input
                    type="search"
                    placeholder="Search documents"
                    value={filter}
                    onChange={(e) => search(e.target.value)}
                  />
                  <select
                    aria-label="File type"
                    value={type}
                    onChange={(e) => ext(e.target.value)}
                  >
                    <option value="">All types</option>
                    {["pdf", "txt", "md", "markdown"].map((v) => (
                      <option key={v}>{v}</option>
                    ))}
                  </select>
                </div>
                {filtered.map((d) => (
                  <div className="row" key={d._id}>
                    <button
                      className="item"
                      onClick={() =>
                        act(async () => {
                          setDoc(await api("documents/" + d._id));
                          setChunks([]);
                        })
                      }
                    >
                      <b>{d.name}</b>
                      <p>
                        {d.name.split(".").pop()?.toUpperCase()} ·{" "}
                        {d.bytes.toLocaleString()} B ·{" "}
                        {d.stats?.page_count
                          ? `${d.stats.page_count} pages · `
                          : ""}
                        <span
                          className={
                            d.index_status === "failed" ? "bad" : "good"
                          }
                        >
                          {d.index_status === "indexing"
                            ? "Indexing…"
                            : d.index_status === "failed"
                              ? "Index error"
                              : "Extracted"}
                        </span>
                      </p>
                    </button>
                    <button
                      aria-label={"Delete " + d.name}
                      onClick={() => {
                        if (confirm("Delete " + d.name + "?"))
                          void act(async () => {
                            await api(
                              "documents/" + d._id,
                              undefined,
                              "DELETE",
                            );
                            setDoc(undefined);
                            await refresh();
                          }, "Deleted");
                      }}
                    >
                      <Trash2 />
                    </button>
                  </div>
                ))}
                {!filtered.length && <p>No matching documents.</p>}
              </section>
              <section className="panel">
                {doc ? (
                  <>
                    <div className="row">
                      <h2>{doc.name}</h2>
                      <button
                        type="button"
                        onClick={() =>
                          setViewer({
                            docId: doc._id,
                            page: 1,
                          })
                        }
                      >
                        <Eye />
                        Open Page Viewer
                      </button>
                    </div>
                    <code>{doc._id}</code>
                    {doc.stats && (
                      <div className="tools">
                        <span className="pill">
                          {doc.stats.page_count} pages
                        </span>
                        <span className="pill">
                          {doc.stats.word_count.toLocaleString()} words
                        </span>
                        <span className="pill">
                          {doc.stats.paragraph_count} paragraphs
                        </span>
                        <span className="pill">
                          {doc.stats.character_count.toLocaleString()} chars
                        </span>
                      </div>
                    )}
                    {(doc.warnings ?? []).map((w, i) => (
                      <p role="alert" key={i}>
                        {w}
                      </p>
                    ))}
                    <pre>{doc.text}</pre>
                    {editor}
                    <button
                      className="primary"
                      onClick={() =>
                        act(async () =>
                          setChunks(
                            await api(
                              "documents/" + doc._id + "/chunks",
                              config,
                            ),
                          ),
                        )
                      }
                    >
                      Inspect chunks
                    </button>
                    {chunks.length > 0 && <h3>{chunks.length} chunks</h3>}
                    {chunks.map((c, i) => (
                      <div key={i} className="passage">
                        <code>
                          #{i + 1} · p.{c.page ?? 1} · {c.start}–{c.end} ·{" "}
                          {c.tokens} tokens
                        </code>
                        <p>{c.text}</p>
                      </div>
                    ))}
                  </>
                ) : (
                  <p>
                    Select a document to preview text, page statistics, and
                    chunks.
                  </p>
                )}
              </section>
            </div>
          )}

          <div hidden={page !== "Evaluation Datasets"}>
            <Datasets
              docs={docs}
              sets={sets}
              api={api}
              act={act}
              refresh={refresh}
              onRunBatch={runBatch}
            />
          </div>

          {page === "Experiments" && (
            <section className="panel">
              <h2>Experiment configuration</h2>
              <label>
                Evaluation dataset
                <select
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                >
                  <option value="">Select dataset</option>
                  {sets.map((s) => (
                    <option key={s._id} value={s._id}>
                      {s.name} {s.synthetic ? "(Synthetic)" : ""} ·{" "}
                      {s.version.slice(0, 8)}
                    </option>
                  ))}
                </select>
              </label>
              {editor}
              <div className="tools">
                <button
                  className="primary"
                  disabled={!dataset}
                  onClick={() =>
                    act(async () => {
                      await api("experiments", { dataset, config });
                      await loadRuns();
                    }, "Experiment submitted")
                  }
                >
                  <Play />
                  Start experiment
                </button>
                <button
                  type="button"
                  disabled={!dataset}
                  onClick={() => runBatch(dataset)}
                >
                  <Play />
                  Run all 3 strategies (Dense · BM25 · Hybrid)
                </button>
              </div>
            </section>
          )}
          {["Experiments", "Reports", "Compare"].includes(page) && (
            <RunList
              runs={runs}
              inspect={inspect}
              cancel={cancelRun}
              ids={ids}
              select={
                page === "Compare"
                  ? (values) => {
                      setIds(values);
                      setComparison([]);
                    }
                  : undefined
              }
            />
          )}
          {page === "Compare" && (
            <>
              <button
                disabled={ids.length < 2}
                className="primary"
                onClick={() =>
                  act(async () => {
                    await api("compare", ids);
                    setComparison(
                      await Promise.all(
                        ids.map((id) => api<Run>("experiments/" + id)),
                      ),
                    );
                  })
                }
              >
                Compare selected
              </button>
              {comparison.length > 0 && <Differences runs={comparison} />}
            </>
          )}
          {detail && (
            <div id="detail">
              <Detail
                run={detail}
                save={(kind) =>
                  act(
                    () => download(project._id, detail._id, kind),
                    "Report downloaded",
                  )
                }
                judge={(n) =>
                  act(async () => {
                    await api("experiments/" + detail._id + "/judge/" + n, {});
                    await show(detail._id);
                  })
                }
                onOpenViewer={setViewer}
              />
            </div>
          )}
          {page === "Settings" && (
            <section className="panel">
              <h2>{project.name}</h2>
              <p>{email}</p>
              <code>{project._id}</code>
              <p>
                Use the header to switch projects, create a project, change
                theme or sign out. Sessions last up to eight hours.
              </p>
              <p>
                Local CPU embeddings · Qdrant in memory · Host Ollama (
                <code>qwen2.5:3b</code>) · Max upload {MAX_UPLOAD_MIB} MiB
              </p>
            </section>
          )}
        </fieldset>
      )}
      {viewer && (
        <DocumentViewer
          project={project._id}
          api={api}
          target={viewer}
          onClose={() => setViewer(undefined)}
        />
      )}
    </>
  );
}
