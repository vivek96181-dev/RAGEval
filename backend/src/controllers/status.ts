import type { RequestHandler } from "express";
import type { Checks } from "../services/dependencies.js";
export function readiness(checks: Checks): RequestHandler {
  return async (_req, res) => {
    const [mongodb, ai] = await Promise.all([checks.mongodb(), checks.ai()]);
    const ready = mongodb && ai;
    res.status(ready ? 200 : 503).json({ ready, mongodb, ai });
  };
}
