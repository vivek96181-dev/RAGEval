import { useEffect, useState } from "react";
import {
  defaults,
  request,
  type Doc,
  type Dataset,
  type Hit,
  type Answer,
  type Run,
} from "../services/core";
import { Detail, Evidence, Metrics } from "../components/Results";
const options = {
  embedding: [defaults.embedding, "BAAI/bge-small-en-v1.5"],
  strategy: ["fixed", "recursive", "sentence"],
  method: ["dense", "bm25", "hybrid"],
  generation: ["none", "qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b"],
};
export function Workspace({ page }: { page: string }) {
  const [config, setConfig] = useState(defaults);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [doc, setDoc] = useState<Doc>();
  const [chunks, setChunks] = useState<Hit[]>([]);
  const [answer, setAnswer] = useState<Answer>();
  const [question, setQuestion] = useState("");
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [json, setJson] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [ids, setIds] = useState<string[]>([]);
  const [detail, setDetail] = useState<Run>();
  const [comparison, setComparison] = useState<Run[]>([]);
  async function act(work: () => Promise<void>, success = "") {
    setBusy(true);
    setMessage("");
    try {
      await work();
      setMessage(success);
    } catch (e) {
      setMessage(e instanceof Error ? e.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }
  async function loadDocs() {
    setDocs(await request("documents"));
  }
  async function loadSets() {
    setDatasets(await request("datasets"));
  }
  async function loadRuns() {
    setRuns(await request("experiments"));
  }
  async function show(id: string) {
    setDetail(await request("experiments/" + id));
  }
  useEffect(() => {
    void act(async () => {
      if (page === "Documents") await loadDocs();
      if (["Datasets", "Experiments"].includes(page)) await loadSets();
      if (["Experiments", "Results"].includes(page)) await loadRuns();
    });
  }, [page]);
  const active = runs.some((r) => ["queued", "running"].includes(r.status));
  useEffect(() => {
    if (!active || !["Experiments", "Results"].includes(page)) return;
    const timer = setInterval(() => {
      loadRuns().catch(() =>
        setMessage("Polling failed. Refresh to reconnect."),
      );
    }, 1500);
    return () => clearInterval(timer);
  }, [active, page]);
  const editor = (
    <div className="flex flex-wrap gap-3">
      {Object.entries(options)
        .filter(
          ([key]) =>
            page !== "Documents" || ["strategy", "embedding"].includes(key),
        )
        .map(([key, values]) => (
          <label key={key}>
            {key}
            <select
              value={config[key as keyof typeof options]}
              onChange={(e) => setConfig({ ...config, [key]: e.target.value })}
            >
              {values.map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </label>
        ))}
      {(["size", "overlap", "k"] as const)
        .filter((key) => page !== "Documents" || key !== "k")
        .map((key) => (
          <label key={key}>
            {key}
            <input
              className="w-24"
              type="number"
              value={config[key]}
              onChange={(e) =>
                setConfig({ ...config, [key]: Number(e.target.value) })
              }
            />
          </label>
        ))}
    </div>
  );
  return (
    <main className="workspace">
      <h1>{page}</h1>
      <p role="status">{busy ? "Working…" : message}</p>
      <fieldset disabled={busy}>
        {page === "Documents" && (
          <>
            <label>
              Upload PDF, TXT or Markdown (5 MiB)
              <input
                type="file"
                accept=".pdf,.md,.txt,.markdown"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = "";
                  if (f)
                    void act(async () => {
                      setDoc(
                        await request(
                          "documents?name=" + encodeURIComponent(f.name),
                          f,
                        ),
                      );
                      setChunks([]);
                      await loadDocs();
                    }, "Uploaded");
                }}
              />
            </label>
            {docs.map((d) => (
              <article key={d._id}>
                {d.name} · {d.characters} characters · {d._id}{" "}
                <button
                  onClick={() =>
                    act(async () => {
                      setDoc(await request("documents/" + d._id));
                      setChunks([]);
                    })
                  }
                >
                  Preview
                </button>{" "}
                <button
                  onClick={() => {
                    if (confirm("Delete " + d.name + "?"))
                      void act(async () => {
                        await request(
                          "documents/" + d._id,
                          undefined,
                          "DELETE",
                        );
                        setDoc(undefined);
                        await loadDocs();
                      }, "Deleted");
                  }}
                >
                  Delete
                </button>
              </article>
            ))}
            {doc && (
              <>
                <pre>{doc.text}</pre>
                {editor}
                <button
                  onClick={() =>
                    act(async () =>
                      setChunks(
                        await request(
                          "documents/" + doc._id + "/chunks",
                          config,
                        ),
                      ),
                    )
                  }
                >
                  Preview chunks
                </button>
                {chunks.length > 0 && <h2>{chunks.length} chunks</h2>}
                {chunks.map((h) => (
                  <article key={h.start}>
                    {h.start}–{h.end} · {h.tokens} tokens<p>{h.text}</p>
                  </article>
                ))}
              </>
            )}
          </>
        )}
        {page === "Playground" && (
          <>
            {editor}
            <label>
              Question
              <input
                className="w-full"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
            </label>
            <button
              disabled={!question.trim()}
              onClick={() =>
                act(async () => {
                  setAnswer(undefined);
                  setAnswer(await request("ask", { question, config }));
                })
              }
            >
              Run query
            </button>
            {answer && <Evidence data={answer} prefix="hit" />}
          </>
        )}
        {page === "Datasets" && (
          <>
            <p>
              Enter JSON or import a file. Use a document UUID or unique
              filename and character offsets.
            </p>
            <input
              aria-label="Import JSON"
              type="file"
              accept=".json"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void act(async () => setJson(await file.text()));
              }}
            />
            <textarea
              aria-label="Dataset JSON"
              rows={9}
              value={json}
              onChange={(e) => setJson(e.target.value)}
              placeholder={
                '{"name":"…","items":[{"question":"…","expected":"…","spans":[{"document":"…","start":0,"end":10,"grade":1}]}]}'
              }
            />
            <button
              disabled={!json}
              onClick={() =>
                act(async () => {
                  await request("datasets", JSON.parse(json));
                  await loadSets();
                  setJson("");
                }, "Dataset saved")
              }
            >
              Save dataset
            </button>
            {datasets.map((d) => (
              <details key={d._id}>
                <summary>
                  {d.name} · {d.items.length} questions
                </summary>
                <pre>{JSON.stringify(d, null, 2)}</pre>
              </details>
            ))}
          </>
        )}
        {page === "Experiments" && (
          <>
            {editor}
            <label>
              Dataset
              <select
                value={dataset}
                onChange={(e) => setDataset(e.target.value)}
              >
                <option value="">Select dataset</option>
                {datasets.map((d) => (
                  <option key={d._id} value={d._id}>
                    {d.name} · {d._id.slice(0, 6)}
                  </option>
                ))}
              </select>
            </label>
            <button
              disabled={!dataset}
              onClick={() =>
                act(async () => {
                  await request("experiments", { dataset, config });
                  await loadRuns();
                }, "Queued")
              }
            >
              Start experiment
            </button>
          </>
        )}
        {["Results", "Experiments"].includes(page) && (
          <>
            <button onClick={() => act(loadRuns)}>Refresh</button>
            {runs.map((r) => (
              <article key={r._id}>
                {page === "Results" && r.status === "completed" && (
                  <input
                    type="checkbox"
                    aria-label={"Compare " + r._id}
                    checked={ids.includes(r._id)}
                    onChange={(e) => {
                      setIds(
                        e.target.checked
                          ? [...ids, r._id]
                          : ids.filter((id) => id !== r._id),
                      );
                      setComparison([]);
                    }}
                  />
                )}
                {r.name} · {r.config.method} · {r._id.slice(0, 6)} · {r.status}{" "}
                {r.progress}/{r.total} {r.error}{" "}
                <button onClick={() => act(() => show(r._id))}>Inspect</button>
              </article>
            ))}
            {page === "Results" && (
              <>
                <button
                  disabled={ids.length < 2}
                  onClick={() =>
                    act(async () =>
                      setComparison(await request("compare", ids)),
                    )
                  }
                >
                  Compare selected
                </button>
                {comparison.length > 0 && <Metrics runs={comparison} />}
              </>
            )}
            {detail && (
              <Detail
                run={detail}
                judge={(n) =>
                  act(async () => {
                    await request(
                      "experiments/" + detail._id + "/judge/" + n,
                      {},
                    );
                    await show(detail._id);
                  })
                }
              />
            )}
          </>
        )}
      </fieldset>
    </main>
  );
}
