import { Service } from "../components/Service";
import { useStatus } from "../hooks/useStatus";
export function Dashboard() {
  const { status, recheck } = useStatus();
  return (
    <main className="mx-auto max-w-xl px-5 pt-[12vh]">
      <p className="font-bold text-teal-700 tracking-tight text-xl">RAGEval</p>
      <h1 className="text-3xl font-semibold mt-4 mb-7 tracking-tight">
        Service status
      </h1>
      <dl
        aria-live="polite"
        className="bg-white border border-slate-200 rounded-2xl divide-y divide-slate-100 px-6 shadow-sm"
      >
        <Service label="Express API" state={status.api} />
        <Service label="MongoDB" state={status.mongodb} />
        <Service label="Python AI service" state={status.ai} />
      </dl>
      <button
        disabled={status.api === "Checking"}
        onClick={recheck}
        className="mt-6 rounded-lg bg-teal-800 text-white px-5 py-2 font-medium hover:bg-teal-900 disabled:opacity-60 cursor-pointer"
      >
        Recheck
      </button>
    </main>
  );
}
