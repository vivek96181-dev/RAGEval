import { useState } from "react";
import { Plus, Upload } from "lucide-react";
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
}: {
  docs: Doc[];
  sets: Dataset[];
  api: Client;
  act: Task;
  refresh: () => Promise<void>;
}) {
  const [name, title] = useState("");
  const [items, edit] = useState([blank()]);
  const [index, focus] = useState(0);
  const [source, show] = useState<Doc>();
  const [search, filter] = useState("");
  const [grade, rate] = useState(1);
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
          New dataset
        </button>
        {!sets.length && (
          <p>No datasets yet. Import JSON or annotate your first question.</p>
        )}
        {sets
          .filter((d) =>
            (d.name + " " + d.items.map((q) => q.question).join(" "))
              .toLowerCase()
              .includes(search.toLowerCase()),
          )
          .map((d) => (
            <button key={d._id} className="item" onClick={() => open(d)}>
              <b>{d.name}</b>
              <p>
                {d.items.length} questions · v {d.version.slice(0, 10)}
              </p>
            </button>
          ))}
      </div>
      <section className="panel">
        <h2>Annotation editor</h2>
        <p>
          Saving creates a new snapshot. Existing experiments stay unchanged.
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
                {i + 1}. {q.question.slice(0, 32) || "Untitled"}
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
                  <select value={grade} onChange={(e) => rate(+e.target.value)}>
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
                          if (original[i] === "\r" && original[i + 1] === "\n")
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
                  {docs.find((d) => d._id === s.document)?.name} · {s.start}–
                  {s.end} · grade {s.grade}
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
  );
}
