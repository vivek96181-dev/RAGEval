import { useState } from "react";
import { Plus, Upload, Sparkles, Play } from "lucide-react";
import {
  type Doc,
  type Dataset,
  type Example,
  type Client,
} from "../services/core";
export type Task = (
  work: () => Promise<void>,
  success?: string,
) => Promise<void>;
const blank = (): Example => ({ question: "", expected: "", spans: [] });
export function Datasets({
  docs,
  sets,
  api,
  act,
  refresh,
  onRunBatch,
}: {
  docs: Doc[];
  sets: Dataset[];
  api: Client;
  act: Task;
  refresh: () => Promise<void>;
  onRunBatch?: (datasetId: string) => void;
}) {
  const [name, title] = useState("");
  const [items, edit] = useState([blank()]);
  const [index, focus] = useState(0);
  const [source, show] = useState<Doc>();
  const [search, filter] = useState("");
  const [grade, rate] = useState(1);
  const [genName, setGenName] = useState("Auto-generated benchmark");
  const [genCount, setGenCount] = useState(8);
  const [genDocs, setGenDocs] = useState<string[]>([]);
  const [genModel, setGenModel] = useState("qwen2.5:3b");

  const current = items[index];
  function change(patch: Partial<Example>) {
    edit(items.map((q, i) => (i === index ? { ...q, ...patch } : q)));
  }
  function open(set: Dataset) {
    title(set.name);
    edit(set.items);
    focus(0);
  }
  const span = current.spans;
  return (
    <>
      <section className="panel">
        <div className="row">
          <div>
            <h2>Auto Generate Evaluation Dataset</h2>
            <p>
              Automatically generate factual, explanation, comparative,
              multi-passage, and unanswerable questions verified against your
              uploaded documents. Generated datasets are clearly badged as{" "}
              <strong>Synthetic / Provisional</strong>.
            </p>
          </div>
          <span className="pill warn">Provisional / Synthetic</span>
        </div>
        <div className="fields">
          <label>
            Dataset name
            <input
              value={genName}
              onChange={(e) => setGenName(e.target.value)}
              maxLength={100}
            />
          </label>
          <label>
            Question count
            <input
              type="number"
              min={3}
              max={25}
              value={genCount}
              onChange={(e) => setGenCount(Number(e.target.value))}
            />
          </label>
          <label>
            Generator model
            <select
              value={genModel}
              onChange={(e) => setGenModel(e.target.value)}
            >
              <option value="qwen2.5:3b">qwen2.5:3b</option>
              <option value="qwen2.5:1.5b">qwen2.5:1.5b</option>
              <option value="qwen3:4b">qwen3:4b</option>
            </select>
          </label>
        </div>
        <details>
          <summary>
            Source documents ({genDocs.length || "All"} of {docs.length})
          </summary>
          {docs.map((d) => (
            <label key={d._id} className="inline">
              <input
                type="checkbox"
                checked={genDocs.includes(d._id)}
                onChange={(e) =>
                  setGenDocs(
                    e.target.checked
                      ? [...genDocs, d._id]
                      : genDocs.filter((id) => id !== d._id),
                  )
                }
              />
              {d.name} · {d._id.slice(0, 6)}
            </label>
          ))}
        </details>
        <button
          type="button"
          className="primary"
          disabled={!docs.length || !genName.trim()}
          onClick={() =>
            act(async () => {
              const created = await api<Dataset>("datasets/generate", {
                name: genName,
                count: genCount,
                generation: genModel,
                documents: genDocs.length ? genDocs : undefined,
              });
              open(created);
              await refresh();
            }, "Synthetic dataset generated")
          }
        >
          <Sparkles />
          Generate Evaluation Dataset
        </button>
      </section>

      <div className="split">
        <div className="panel">
          <h2>Dataset library</h2>
          <input
            type="search"
            aria-label="Search datasets"
            placeholder="Search datasets or questions"
            value={search}
            onChange={(e) => filter(e.target.value)}
          />
          <label className="drop">
            <Upload /> Import JSON
            <input
              type="file"
              accept=".json"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                if (file)
                  void act(async () => {
                    const saved = await api<Dataset>(
                      "datasets",
                      JSON.parse(await file.text()),
                    );
                    open(saved);
                    await refresh();
                  }, "Dataset imported");
              }}
            />
          </label>
          <button
            onClick={() => {
              title("");
              edit([blank()]);
              focus(0);
            }}
          >
            <Plus />
            New manual dataset
          </button>
          {!sets.length && (
            <p>
              No datasets yet. Click Generate Evaluation Dataset above or import
              JSON.
            </p>
          )}
          {sets
            .filter((d) =>
              (d.name + " " + d.items.map((q) => q.question).join(" "))
                .toLowerCase()
                .includes(search.toLowerCase()),
            )
            .map((d) => (
              <div className="output" key={d._id}>
                <button className="item" onClick={() => open(d)}>
                  <div className="row">
                    <b>{d.name}</b>
                    <span className={"pill " + (d.synthetic ? "warn" : "good")}>
                      {d.synthetic ? "Synthetic" : "Verified"}
                    </span>
                  </div>
                  <p>
                    {d.items.length} questions · v {d.version.slice(0, 10)}
                  </p>
                </button>
                {onRunBatch && (
                  <button
                    type="button"
                    onClick={() => onRunBatch(d._id)}
                  >
                    <Play />
                    Run Benchmark (Dense · BM25 · Hybrid)
                  </button>
                )}
              </div>
            ))}
        </div>

        <section className="panel">
          <h2>Annotation editor (Optional Advanced)</h2>
          <p>
            Inspect or manually edit questions and source spans. Saving creates
            a new snapshot.
          </p>
          <label>
            Dataset name
            <input value={name} onChange={(e) => title(e.target.value)} />
          </label>
          <div className="tools">
            <select
              aria-label="Question number"
              value={index}
              onChange={(e) => focus(+e.target.value)}
            >
              {items.map((q, i) => (
                <option key={i} value={i}>
                  {i + 1}. {q.category ? `[${q.category}] ` : ""}
                  {q.question.slice(0, 32) || "Untitled"}
                </option>
              ))}
            </select>
            <button
              onClick={() => {
                edit([...items, blank()]);
                focus(items.length);
              }}
            >
              Add question
            </button>
            <button
              disabled={items.length === 1}
              onClick={() => {
                edit(items.filter((_, i) => i !== index));
                focus(0);
              }}
            >
              Remove
            </button>
          </div>
          <label>
            Question
            <input
              value={current.question}
              onChange={(e) => change({ question: e.target.value })}
            />
          </label>
          <label className="inline">
            <input
              type="checkbox"
              checked={!!current.unanswerable}
              onChange={(e) =>
                change({
                  unanswerable: e.target.checked,
                  expected: e.target.checked ? "Insufficient context" : "",
                  spans: [],
                })
              }
            />
            Unanswerable
          </label>
          <label>
            Expected answer
            <input
              disabled={current.unanswerable}
              value={current.expected}
              onChange={(e) => change({ expected: e.target.value })}
            />
          </label>
          {!current.unanswerable && (
            <>
              <label>
                Source document
                <select
                  value={source?._id ?? ""}
                  onChange={(e) => {
                    const id = e.target.value;
                    void act(async () =>
                      show(id ? await api("documents/" + id) : undefined),
                    );
                  }}
                >
                  <option value="">Select a document</option>
                  {docs.map((d) => (
                    <option key={d._id} value={d._id}>
                      {d.name} · {d._id.slice(0, 6)}
                    </option>
                  ))}
                </select>
              </label>
              {source && (
                <>
                  <label>
                    Relevance grade
                    <select
                      value={grade}
                      onChange={(e) => rate(+e.target.value)}
                    >
                      {[1, 2, 3, 4, 5].map((n) => (
                        <option key={n}>{n}</option>
                      ))}
                    </select>
                  </label>
                  <p>Select text below to add a reference span.</p>
                  <textarea
                    key={source._id}
                    readOnly
                    aria-label="Source text"
                    value={source.text}
                    rows={6}
                    id="annotation"
                  />
                  <button
                    onClick={() =>
                      act(async () => {
                        const el =
                          document.querySelector<HTMLTextAreaElement>(
                            "#annotation",
                          )!;
                        const original = Array.from(source.text);
                        let pos = 0;
                        function offset(to: number) {
                          let i = 0;
                          for (; i < original.length && pos < to; i++) {
                            if (
                              original[i] === "\r" &&
                              original[i + 1] === "\n"
                            )
                              continue;
                            pos += original[i].length;
                          }
                          pos = 0;
                          return i;
                        }
                        const start = offset(el.selectionStart),
                          end = offset(el.selectionEnd);
                        if (start === end)
                          throw Error("Select source text first.");
                        change({
                          spans: [
                            ...span,
                            { start, end, document: source._id, grade },
                          ],
                        });
                      })
                    }
                  >
                    Add selected span
                  </button>
                </>
              )}
              {span.map((s, i) => (
                <div className="row" key={i}>
                  <code>
                    {docs.find((d) => d._id === s.document)?.name} ·{" "}
                    {s.page ? `p.${s.page} · ` : ""}
                    {s.start}–{s.end} · grade {s.grade}
                  </code>
                  <button
                    onClick={() =>
                      change({ spans: span.filter((_, j) => j !== i) })
                    }
                  >
                    Remove span
                  </button>
                </div>
              ))}
            </>
          )}
          <button
            className="primary"
            onClick={() =>
              act(async () => {
                open(await api("datasets", { name, items }));
                await refresh();
              }, "Version saved")
            }
          >
            Save version
          </button>
        </section>
      </div>
    </>
  );
}
