import type { ErrorRequestHandler } from "express";
import { log } from "../services/dependencies.js";
export const errors: ErrorRequestHandler = (_error, _req, res, _next) => {
  if (res.headersSent) return _next(_error);
  if (_error?.status === 413) {
    res.status(413).json({ error: "Upload exceeds 5 MiB" });
    return;
  }
  log("request_failed");
  res.status(500).json({ error: "Internal server error" });
};
