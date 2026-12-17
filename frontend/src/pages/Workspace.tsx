import { useEffect, useState, useMemo } from "react";
import { UploadCloud, Search, Play, Trash2, RefreshCw } from "lucide-react";
import {
  client,
  defaults,
  download,
  type Project,
  type Doc,
  type Dataset,
  type Hit,
  type Answer,
  type Run,
} from "../services/core";
import { Controls } from "../components/Controls";
import {
  AnswerBox,
  Evidence,
  Overview,
  Detail,
  Differences,
  RunList,
} from "../components/Results";
import { Datasets } from "./Datasets";
const captions: Record<string, string> = {
  Overview: "Project activity and benchmark performance.",
  Documents: "Manage the sources behind your experiments.",
  "RAG Playground": "Test a question and trace its evidence.",
  "Evaluation Datasets":
    "Build versioned question sets with source annotations.",
  Experiments: "Run a reproducible configuration against your corpus.",
  Compare:
    "Inspect quality and latency on matching dataset and corpus versions.",
  Reports: "Inspect experiment snapshots and download reports.",
  Settings: "Account and local project preferences.",
};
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
  const [answer, setAnswer] = useState<Answer>();
  const [question, setQuestion] = useState("");
  const [selected, select] = useState<string[]>([]);
  const [sets, setSets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [ids, setIds] = useState<string[]>([]);
  const [detail, setDetail] = useState<Run>();
  const [comparison, setComparison] = useState<Run[]>([]);
  const [filter, search] = useState("");
  const [type, ext] = useState("");
  const [loaded, ready] = useState(false);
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
    const [d, s, r] = await Promise.all([
      api<Doc[]>("documents"),
      api<Dataset[]>("datasets"),
      api<Run[]>("experiments"),
    ]);
    setDocs(d);
    setSets(s);
    setRuns(r);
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
  function upload(f?: File) {
    if (!f || busy) return;
    void act(async () => {
      if (f.size > 5242880) throw Error("Maximum upload 5 MiB");
      setDoc(await api("documents?name=" + encodeURIComponent(f.name), f));
      setChunks([]);
      setAnswer(undefined);
      await refresh();
    }, "Document extracted");
  }
  const editor = (
    <Controls
      value={config}
      set={(c) => {
        setConfig(c);
        setChunks([]);
        setAnswer(undefined);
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
      {loaded && (
        <fieldset disabled={busy}>
          {page === "Overview" && (
            <Overview
              documents={docs.length}
              datasets={sets.length}
              runs={runs}
              inspect={inspect}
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
                  Drop or choose a file<p>PDF, TXT or Markdown · 5 MiB</p>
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
                        <span className="good">Extracted</span>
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
                            select([]);
                            setAnswer(undefined);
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
                    <h2>{doc.name}</h2>
                    <code>{doc._id}</code>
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
                          #{i + 1} · {c.start}–{c.end} · {c.tokens} tokens
                        </code>
                        <p>{c.text}</p>
                      </div>
                    ))}
                  </>
                ) : (
                  <p>
                    Select a document to preview text and inspect its chunks.
                  </p>
                )}
              </section>
            </div>
          )}
          {page === "RAG Playground" && (
            <div className="split">
              <section className="panel">
                <h2>Query setup</h2>
                <label>
                  Question
                  <textarea
                    rows={3}
                    value={question}
                    onChange={(e) => {
                      setQuestion(e.target.value);
                      setAnswer(undefined);
                    }}
                    placeholder="Ask a question about the selected sources…"
                  />
                </label>
                <details>
                  <summary>
                    {project.name} · {selected.length || "All"} documents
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
                {editor}
                <button
                  disabled={!question.trim()}
                  className="primary"
                  onClick={() =>
                    act(async () => {
                      setAnswer(undefined);
                      setAnswer(
                        await api("ask", {
                          question,
                          config,
                          documents: selected.length ? selected : undefined,
                        }),
                      );
                    }, "Query complete")
                  }
                >
                  <Play />
                  Run query
                </button>
                {answer && <AnswerBox data={answer} prefix="hit" />}
              </section>
              <section className="panel">
                <h2>Retrieved passages</h2>
                {answer ? (
                  <Evidence data={answer} prefix="hit" />
                ) : (
                  <p>Run a query to inspect ranked passages and citations.</p>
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
                      {s.name} · {s.version.slice(0, 8)}
                    </option>
                  ))}
                </select>
              </label>
              {editor}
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
            </section>
          )}
          {["Experiments", "Reports", "Compare"].includes(page) && (
            <RunList
              runs={runs}
              inspect={inspect}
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
                Local CPU embeddings · Qdrant in memory · Ollama on loopback
              </p>
            </section>
          )}
        </fieldset>
      )}
    </>
  );
}
