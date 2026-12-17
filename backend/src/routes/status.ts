import { Router } from "express";
import { z } from "zod";
import { readiness } from "../controllers/status.js";
import type { Checks } from "../services/dependencies.js";
const noParameters = z.strictObject({});
export function statusRoutes(environment: string, checks: Checks): Router {
  const router = Router();
  router.get(["/health", "/ready"], (req, res, next) => {
    res.set("Cache-Control", "no-store");
    if (!noParameters.safeParse(req.query).success) {
      res.status(400).json({ error: "Unexpected query parameters" });
      return;
    }
    next();
  });
  router.get("/health", (_req, res) => {
    res.json({
      status: "ok",
      name: "RAGEval API",
      version: "0.1.0",
      environment,
    });
  });
  router.get("/ready", readiness(checks));
  return router;
}
