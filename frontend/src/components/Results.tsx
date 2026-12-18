import {
  CheckCircle2,
  Download,
  AlertTriangle,
  Files,
  Database,
  FlaskConical,
  Clock3,
  Eye,
  XCircle,
} from "lucide-react";
import { type Answer, type Run, type Row } from "../services/core";
import type { ViewerTarget } from "./DocumentViewer";

export const fmt = (v?: number | null) =>
  v == null
    ? "N/A"
    : Number(v.toFixed(3)).toLocaleString("en-US", {
        maximumFractionDigits: 3,
      });

export const short = (r: Run) =>
  r.config.method.toUpperCase() + " · " + r._id.slice(0, 6);

export const failure = (r: Row) =>
  [
    r.recall < 1 ? "Retrieval miss" : "",
    r.exact === 0 ? "Answer mismatch" : "",
    r.abstention === 0 ? "Incorrect abstention behavior" : "",
    ["unavailable", "rejected"].includes(r.validation) ? r.validation : "",
  ]
    .filter(Boolean)
    .join(" · ");

export function AnswerBox({
  data,
  prefix,
  onOpenViewer,
}: {
  data: Answer;
  prefix: string;
  onOpenViewer?: (target: ViewerTarget) => void;
}) {
  return (
    <div className="output">
      <div className="row">
        <h3>Answer</h3>
        <div className="tools">
          {data.route && <span className="pill">{data.route}</span>}
          {data.analysis_scope && (
            <span className="pill">{data.analysis_scope.replaceAll("_", " ")}</span>
          )}
          <span className={"pill " + (data.citation ? "good" : "warn")}>
            {data.validation === "verified"
              ? "Citation matched"
              : data.validation}
          </span>
        </div>
      </div>
      {data.scope_detail && <p>{data.scope_detail}</p>}
      {data.warning && <p role="alert">{data.warning}</p>}
      <h2>
        {data.answer ?? "Retrieval only"}{" "}
        {data.citation && (
          <a
            href={"#" + prefix + data.citation}
            onClick={(e) => {
              e.preventDefault();
              document
                .getElementById(prefix + data.citation)
                ?.scrollIntoView({ block: "center" });
            }}
          >
            [{data.citation}]
          </a>
        )}
      </h2>
      {data.cited_document && data.cited_page && (
        <div className="citation-card">
          <div className="row">
            <code>
              {data.cited_document_name} · Page {data.cited_page} · offsets{" "}
              {data.cited_start}–{data.cited_end}
            </code>
            {onOpenViewer && (
              <button
                type="button"
                onClick={() =>
                  onOpenViewer({
                    docId: data.cited_document!,
                    page: data.cited_page!,
                    start: data.sentence_start ?? data.cited_start,
                    end: data.sentence_end ?? data.cited_end,
                    highlight: data.cited_sentence ?? data.answer ?? "",
                  })
                }
              >
                <Eye />
                View in Document
              </button>
            )}
          </div>
          {data.cited_sentence && (
            <p>
              <strong>Relevant sentence:</strong> {data.cited_sentence}
            </p>
          )}
          <small>
            {data.citation_match
              ? "Verbatim substring match verified (does not prove factual correctness)."
              : "Grounded synthesis across cited passages (review source text)."}
          </small>
        </div>
      )}
      {data.rejected && (
        <details>
          <summary>Rejected output · no matching citation</summary>
          <pre>{data.rejected}</pre>
        </details>
      )}
      <p>
        Retrieval {fmt(data.retrieval_ms)} ms · Generation{" "}
        {fmt(data.generation_ms)} ms · Total {fmt(data.total_ms)} ms
        {data.cold_start ? " · cold index" : ""}
      </p>
      <p>
        {data.chunks} chunks · {data.context_ids.length} included ·{" "}
        {data.context_bytes} context bytes
      </p>
    </div>
  );
}

export function Evidence({
  data,
  prefix,
  onOpenViewer,
}: {
  data: Answer;
  prefix: string;
  onOpenViewer?: (target: ViewerTarget) => void;
}) {
  return (
    <>
      {data.hits.length === 0 && <p>No passages matched.</p>}
      {data.hits.map((h, i) => {
        const isCited =
          data.citation === i + 1 ||
          (data.citations?.includes(i + 1) ?? false);
        return (
          <article
            className={"passage " + (isCited ? "cited" : "")}
            id={prefix + (i + 1)}
            key={i}
          >
            <div className="row">
              <strong>
                {i + 1}. {h.name} {h.page ? `· p.${h.page}` : ""}
              </strong>
              <span className="pill">{h.score?.toFixed(4)}</span>
            </div>
            <p>{h.text}</p>
            <div className="row">
              <code title={h.document}>
                {h.document.slice(0, 8)} · {h.start}–{h.end}
              </code>
              <div className="tools">
                {onOpenViewer && (
                  <button
                    type="button"
                    onClick={() =>
                      onOpenViewer({
                        docId: h.document,
                        page: h.page ?? 1,
                        start: h.start,
                        end: h.end,
                        highlight: h.text.slice(0, 120),
                      })
                    }
                  >
                    <Eye />
                    View p.{h.page ?? 1}
                  </button>
                )}
                {isCited ? (
                  <b className="good">
                    <CheckCircle2 /> Cited
                  </b>
                ) : data.context_ids.includes(i + 1) ? (
                  "In context"
                ) : (
                  "Retrieved"
                )}
              </div>
            </div>
          </article>
        );
      })}
    </>
  );
}

const metrics = [
  "precision",
  "recall",
  "mrr",
  "ndcg",
  "exact",
  "f1",
  "abstention",
  "retrieval_ms",
  "generation_ms",
  "total_ms",
];
const labels = [
  "Precision",
  "Recall",
  "MRR",
  "nDCG",
  "Exact",
  "Token F1",
  "Abstention",
  "Retrieval ms",
  "Generation ms",
  "Total ms",
];

export function Charts({ runs }: { runs: Run[] }) {
  return (
    <div className="charts">
      {["Retrieval quality", "Generation quality", "Mean latency · ms"].map(
        (title, col) => {
          const indexes = [
            [0, 1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
          ][col];
          const ceiling =
            col < 2
              ? 1
              : Math.max(
                  0.001,
                  ...runs.flatMap((r) =>
                    indexes.map((i) => r.metrics?.[metrics[i]] ?? 0),
                  ),
                );
          return (
            <section className="panel" key={title}>
              <h3>{title}</h3>
              {indexes.every((i) =>
                runs.every((r) => r.metrics?.[metrics[i]] == null),
              ) ? (
                <p>
                  {col === 1
                    ? "N/A — run with a generation model (e.g. qwen2.5:3b) to measure answer quality."
                    : "No measured scores in this selection."}
                </p>
              ) : (
                indexes.map((i) => (
                  <div key={i} className="metric">
                    <span>{labels[i].replace(" ms", "")}</span>
                    {runs.map((r, j) => {
                      const v = r.metrics?.[metrics[i]];
                      return (
                        <div key={r._id} className="bar" title={short(r)}>
                          {runs.length > 1 && <code>{j + 1}</code>}
                          <div>
                            <i
                              style={{
                                width: ((v ?? 0) / ceiling) * 100 + "%",
                                background: [
                                  "var(--purple)",
                                  "var(--cyan)",
                                  "var(--green)",
                                  "var(--amber)",
                                ][j % 4],
                              }}
                            />
                          </div>
                          <b>{fmt(v)}</b>
                        </div>
                      );
                    })}
                  </div>
                ))
              )}
            </section>
          );
        },
      )}
    </div>
  );
}

export function Summary({ runs }: { runs: Run[] }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Run</th>
            {labels.map((l) => (
              <th key={l}>{l}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {runs.map((r, i) => (
            <tr key={r._id}>
              <td>
                {i + 1} · {short(r)}
                {r.synthetic ? " (synthetic)" : ""}
              </td>
              {metrics.map((k) => (
                <td key={k}>{fmt(r.metrics?.[k])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Differences({ runs }: { runs: Run[] }) {
  return (
    <>
      <Summary runs={runs} />
      <Charts runs={runs} />
      <section className="panel">
        <h3>Question differences</h3>
        <p>
          Compare recall, answer and total time for the same item. Expand a
          question for its evidence.
        </p>
        {runs[0].rows.map((row, i) => (
          <details key={i}>
            <summary>
              {i + 1}. {row.question}
            </summary>
            <p>Reference · {row.expected}</p>
            {runs.map((r) => {
              const item = r.rows[i];
              return (
                <details key={r._id}>
                  <summary>
                    {short(r)} · Recall {fmt(item.recall)} ·{" "}
                    {item.answer ?? "Retrieval only"} · {fmt(item.total_ms)} ms{" "}
                    <span className="warn">{failure(item)}</span>
                  </summary>
                  <Evidence data={item} prefix={r._id + i + "-"} />
                </details>
              );
            })}
          </details>
        ))}
      </section>
    </>
  );
}

export function Detail({
  run,
  judge,
  save,
  onOpenViewer,
}: {
  run: Run;
  judge: (n: number) => void;
  save: (kind: string) => void;
  onOpenViewer?: (target: ViewerTarget) => void;
}) {
  return (
    <section className="panel">
      <div className="row">
        <div className="tools">
          <h2>
            {run.name} · {short(run)}
          </h2>
          {run.synthetic && (
            <span className="pill warn">Synthetic / Provisional</span>
          )}
        </div>
        <div className="tools">
          {["pdf", "csv", "json"].map((kind) => (
            <button key={kind} onClick={() => save(kind)}>
              <Download />
              {kind.toUpperCase()}
            </button>
          ))}
        </div>
      </div>
      <p>
        {run.status} · {run.progress}/{run.total} · {fmt(run.duration_ms)} ms ·{" "}
        {new Date(run.created).toLocaleString()}
      </p>
      {run.error && <p role="alert">{run.error}</p>}
      <details>
        <summary>Configuration, versions & metric definitions</summary>
        <p>
          Precision/Recall/MRR/nDCG require 50% span overlap. Exact Match &
          Token F1 compare answers when generation is active. Citation match
          verifies verbatim substring presence only, not factual correctness.
        </p>
        <pre>
          {JSON.stringify(run.config, null, 2)}
          <br />
          Dataset {run.dataset_version}
          <br />
          Corpus {run.corpus_version}
        </pre>
      </details>
      <Summary runs={[run]} />
      {run.rows.map((row) => (
        <details key={row.number}>
          <summary>
            {row.number}. {row.question}{" "}
            <span className="warn">{failure(row)}</span>
          </summary>
          <p>Expected · {row.expected}</p>
          <p>
            Precision {fmt(row.precision)} · Recall {fmt(row.recall)} · RR{" "}
            {fmt(row.mrr)} · nDCG {fmt(row.ndcg)} · EM {fmt(row.exact)} · F1{" "}
            {fmt(row.f1)} · Abstention {fmt(row.abstention)}
          </p>
          <AnswerBox
            data={row}
            prefix={"row" + row.number + "-"}
            onOpenViewer={onOpenViewer}
          />
          <Evidence
            data={row}
            prefix={"row" + row.number + "-"}
            onOpenViewer={onOpenViewer}
          />
          <p>
            Model opinion on support ·{" "}
            {row.faithfulness == null
              ? "Unavailable"
              : row.faithfulness
                ? "Supported"
                : "Unsupported"}
          </p>
          {row.citation && (
            <button onClick={() => judge(row.number)}>Ask local judge</button>
          )}
        </details>
      ))}
    </section>
  );
}

type ListProps = {
  runs: Run[];
  inspect: (id: string) => void;
  cancel?: (id: string) => void;
  ids?: string[];
  select?: (ids: string[]) => void;
};

export function RunList({ runs, inspect, cancel, ids = [], select }: ListProps) {
  return (
    <div className="panel runlist">
      <h3>{select ? "Select compatible runs" : "Experiment history"}</h3>
      {!runs.length && (
        <p>
          No runs yet. <a href="#experiments">Configure an experiment</a> or{" "}
          <a href="#smart-workspace">ask a question in Smart Workspace</a>.
        </p>
      )}
      {runs.map((r) => (
        <div className="run" key={r._id}>
          <div className="tools">
            {select && (
              <input
                type="checkbox"
                aria-label={"Compare " + short(r)}
                disabled={r.status !== "completed"}
                checked={ids.includes(r._id)}
                onChange={(e) =>
                  select(
                    e.target.checked
                      ? [...ids, r._id]
                      : ids.filter((id) => id !== r._id),
                  )
                }
              />
            )}
            <div>
              <strong>
                {r.name} {r.synthetic ? "· Synthetic" : ""}
              </strong>
              <p>
                {short(r)} · {new Date(r.created).toLocaleString()}
              </p>
            </div>
          </div>
          <div>
            <span
              className={"pill " + (r.status === "completed" ? "good" : "warn")}
            >
              {r.status}
            </span>{" "}
            {r.progress}/{r.total}
            {["queued", "running"].includes(r.status) && (
              <progress max={r.total} value={r.progress} />
            )}
          </div>
          <span>{fmt(r.duration_ms)} ms</span>
          <div className="tools">
            {cancel && ["queued", "running"].includes(r.status) && (
              <button type="button" onClick={() => cancel(r._id)}>
                <XCircle />
                Cancel
              </button>
            )}
            <button onClick={() => inspect(r._id)}>Inspect</button>
          </div>
        </div>
      ))}
    </div>
  );
}

export function Overview({
  runs,
  inspect,
  documents,
  datasets,
  onTrySample,
}: {
  documents: number;
  datasets: number;
  onTrySample?: () => void;
} & ListProps) {
  const done = runs.filter((r) => r.status === "completed"),
    last = done[0];
  const recent = done
    .filter(
      (r) =>
        r.corpus_version === last.corpus_version &&
        r.dataset_version === last.dataset_version,
    )
    .slice(0, 3);
  const failed = runs
    .filter(
      (r) =>
        ["failed", "interrupted", "cancelled"].includes(r.status) ||
        (r.metrics?.exact ?? 1) < 1 ||
        (r.metrics?.recall ?? 1) < 1 ||
        (r.metrics?.abstention ?? 1) < 1,
    )
    .slice(0, 3);
  return (
    <>
      <div className="stats">
        {(
          [
            ["Documents", documents, Files],
            ["Evaluation datasets", datasets, Database],
            ["Completed runs", done.length, FlaskConical],
            [
              "Latest mean latency",
              last ? fmt(last.metrics?.total_ms) + " ms" : "N/A",
              Clock3,
            ],
          ] as const
        ).map(([label, value, Icon]) => (
          <section className="panel" key={String(label)}>
            <Icon />
            <p>{String(label)}</p>
            <h2>{String(value)}</h2>
          </section>
        ))}
      </div>
      {last ? (
        <>
          <div className="row">
            <div>
              <h2>{last.name}</h2>
              <p>
                Dataset {last.dataset_version.slice(0, 8)} · Corpus{" "}
                {last.corpus_version.slice(0, 8)} · Latest compatible runs
              </p>
            </div>
            <a href="#compare">Compare runs →</a>
          </div>
          <div className="tools">
            {recent.map((r, i) => (
              <code key={r._id}>
                {i + 1} · {short(r)}
              </code>
            ))}
          </div>
          <Charts runs={recent} />
        </>
      ) : (
        <section className="panel">
          <h2>Start evaluating in seconds</h2>
          <p>
            1. <a href="#documents">Upload PDF, TXT, or Markdown files</a> (up
            to 25 MiB — automatically extracted & indexed).
            <br />
            2. <a href="#smart-workspace">Open Smart Workspace</a> to ask any
            question or auto-evaluate Dense vs BM25 vs Hybrid.
            <br />
            3. <a href="#evaluation-datasets">Auto-generate a dataset</a> or run
            a one-click sample benchmark below.
          </p>
          {onTrySample && documents === 0 && (
            <button type="button" className="primary" onClick={onTrySample}>
              <FlaskConical />
              Load one-click sample benchmark
            </button>
          )}
        </section>
      )}
      {failed.length > 0 && (
        <section className="panel">
          <h3>
            <AlertTriangle /> Recent failures & misses
          </h3>
          {failed.map((r) => (
            <button key={r._id} onClick={() => inspect(r._id)}>
              {short(r)} · {r.error ?? "Review missed questions"}
            </button>
          ))}
        </section>
      )}
      <RunList runs={runs.slice(0, 5)} inspect={inspect} />
    </>
  );
}
