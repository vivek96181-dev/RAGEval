import { RefreshCw } from "lucide-react";
import { useStatus } from "../hooks/useStatus";
import { Service } from "../components/Service";
export function Dashboard() {
  const { status, recheck } = useStatus();
  return (
    <footer>
      <div className="row">
        <small>Services</small>
        <button
          className="icon"
          aria-label="Recheck"
          title="Recheck"
          disabled={status.api === "Checking"}
          onClick={recheck}
        >
          <RefreshCw />
        </button>
      </div>
      <dl aria-live="polite">
        <Service label="Express API" state={status.api} />
        <Service label="MongoDB" state={status.mongodb} />
        <Service label="Python AI" state={status.ai} />
      </dl>
    </footer>
  );
}
