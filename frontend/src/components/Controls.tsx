import { defaults, type Settings } from "../services/core";
const options = {
  embedding: [defaults.embedding, "BAAI/bge-small-en-v1.5"],
  strategy: ["adaptive", "recursive", "sentence", "fixed"],
  method: ["hybrid", "dense", "bm25"],
  generation: [
    "none",
    "qwen2.5:3b",
    "qwen3:4b",
    "qwen2.5:1.5b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
  ],
};
export function Controls({
  value,
  set,
  chunks = false,
}: {
  value: Settings;
  set: (c: Settings) => void;
  chunks?: boolean;
}) {
  return (
    <div className="fields">
      {(Object.keys(options) as (keyof typeof options)[])
        .filter((k) => !chunks || k === "strategy" || k === "embedding")
        .map((k) => (
          <label key={k}>
            {
              {
                embedding: "Embedding model",
                strategy: "Chunking",
                method: "Retrieval",
                generation: "Generation model",
              }[k]
            }
            <select
              value={value[k]}
              onChange={(e) => set({ ...value, [k]: e.target.value })}
            >
              {options[k].map((v) => (
                <option key={v} value={v}>
                  {v === "none" ? "Retrieval only" : v.split("/").pop()}
                </option>
              ))}
            </select>
          </label>
        ))}
      {(["size", "overlap", "k"] as const)
        .filter((k) => !chunks || k !== "k")
        .map((k) => (
          <label key={k}>
            {{ size: "Chunk size", overlap: "Overlap", k: "Top K" }[k]}
            <input
              type="number"
              required
              min={k === "size" ? 16 : k === "k" ? 1 : 0}
              max={k === "size" ? 4096 : k === "k" ? 15 : value.size - 1}
              value={value[k]}
              onChange={(e) => set({ ...value, [k]: Number(e.target.value) })}
            />
          </label>
        ))}
    </div>
  );
}
