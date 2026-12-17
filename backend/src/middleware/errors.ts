import type { ErrorRequestHandler } from "express";
import { log } from "../services/dependencies.js";
export const errors: ErrorRequestHandler = (_error, _req, res, _next) => {
  if (res.headersSent) return _next(_error);
  log("request_failed");
  res.status(500).json({ error: "Internal server error" });
};
