import type { State } from "../types/status";
export function Service({ label, state }: { label: string; state: State }) {
  const color =
    state === "Connected"
      ? "text-emerald-700 bg-emerald-50"
      : state === "Checking" || state === "Unknown"
        ? "text-slate-600 bg-slate-100"
        : "text-red-700 bg-red-50";
  return (
    <div className="flex items-center justify-between py-5 gap-2">
      <dt className="font-medium">{label}</dt>
      <dd className={"rounded-full px-3 py-1 text-sm " + color}>● {state}</dd>
    </div>
  );
}
