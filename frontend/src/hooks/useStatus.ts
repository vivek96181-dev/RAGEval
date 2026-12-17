import { useEffect, useState } from "react";
import { getStatus } from "../services/api";
import type { Status } from "../types/status";
const loading: Status = {
  api: "Checking",
  mongodb: "Checking",
  ai: "Checking",
};
export function useStatus() {
  const [status, setStatus] = useState(loading);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    getStatus(controller.signal).then((result) => {
      if (!controller.signal.aborted) setStatus(result);
    });
    return () => controller.abort();
  }, [attempt]);
  function recheck(): void {
    setStatus(loading);
    setAttempt((value) => value + 1);
  }
  return { status, recheck };
}
