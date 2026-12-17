import { useState } from "react";
import { Dashboard } from "./pages/Dashboard";
import { Workspace } from "./pages/Workspace";
export function App() {
  const [page, setPage] = useState("Status");
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <nav className="flex flex-wrap gap-5 px-6 py-4 bg-teal-950 text-white">
        <strong>RAGEval</strong>
        {[
          "Status",
          "Documents",
          "Playground",
          "Datasets",
          "Experiments",
          "Results",
        ].map((name) => (
          <a
            key={name}
            href={"#" + name}
            className={page === name ? "underline underline-offset-4" : ""}
            onClick={() => setPage(name)}
          >
            {name}
          </a>
        ))}
      </nav>
      {page === "Status" ? <Dashboard /> : <Workspace key={page} page={page} />}
    </div>
  );
}
