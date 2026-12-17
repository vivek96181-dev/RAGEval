import { core, type Answer, type Run } from "../services/core";
export function Evidence({ data, prefix }: { data: Answer; prefix: string }) {
  return (
    <section>
      <p>
        {data.chunks} chunks · Retrieval {data.retrieval_ms} ms · Generation{" "}
        {data.generation_ms ?? "—"} ms · Total {data.total_ms} ms
      </p>
      <strong>
        {data.answer ?? "Retrieval only"}{" "}
        {data.citation && (
          <a href={"#" + prefix + data.citation}>[{data.citation}]</a>
        )}
      </strong>
      {data.hits.map((h, i) => (
        <article id={prefix + (i + 1)} key={i}>
          <small>
            [{i + 1}] {h.name} · {h.document} · {h.start}–{h.end} · score{" "}
            {h.score?.toFixed(4)}
          </small>
          <p>{h.text}</p>
        </article>
      ))}
    </section>
  );
}
export function Metrics({ runs }: { runs: Run[] }) {
  const keys = Object.keys(runs[0]?.metrics ?? {});
  return (
    <div className="overflow-auto">
      <table>
        <thead>
          <tr>
            <th>Run</th>
            {keys.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r._id}>
              <td>
                {r.config.method} {r._id.slice(0, 6)}
              </td>
              {keys.map((k) => (
                <td key={k}>{r.metrics?.[k]?.toFixed(4) ?? "—"}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Detail({
  run,
  judge,
}: {
  run: Run;
  judge: (n: number) => void;
}) {
  return (
    <section>
      <h2>
        {run.name} · {run.status}
      </h2>
      <p>{run.error}</p>
      <pre>{JSON.stringify(run.config, null, 2)}</pre>
      <Metrics runs={[run]} />
      <a href={core + "experiments/" + run._id + "/csv"}>Download CSV</a> ·{" "}
      <a
        href={core + "experiments/" + run._id}
        target="_blank"
        rel="noreferrer"
      >
        Open JSON
      </a>
      {run.rows.map((row) => (
        <details key={row.number}>
          <summary>
            {row.number}. {row.question} {row.recall < 1 && " · Retrieval miss"}{" "}
            {row.exact === 0 && " · Answer mismatch"}
          </summary>
          <p>Expected: {row.expected}</p>
          <pre>{JSON.stringify(row.spans)}</pre>
          <p>
            Precision {row.precision.toFixed(3)} · Recall {row.recall} · RR{" "}
            {row.mrr} · nDCG {row.ndcg.toFixed(3)} · EM {row.exact ?? "—"} · F1{" "}
            {row.f1 ?? "—"}
          </p>
          <Evidence data={row} prefix={"q" + row.number + "-"} />
          <p>
            Model opinion on support:{" "}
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
