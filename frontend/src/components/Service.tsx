import type { State } from "../types/status";
export function Service({ label, state }: { label: string; state: State }) {
  return (
    <div className="row" title={label + " · " + state}>
      <dt>{label}</dt>
      <dd
        className={
          state === "Connected" ? "good" : state === "Unavailable" ? "bad" : ""
        }
      >
        ● {state}
      </dd>
    </div>
  );
}
