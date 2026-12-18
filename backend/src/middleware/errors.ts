import type { ErrorRequestHandler } from "express";
import { log } from "../services/dependencies.js";
export const errors: ErrorRequestHandler = (_error, _req, res, _next) => {
  if (res.headersSent) return _next(_error);
  if (_error?.status === 413) {
    res.status(413).json({ error: "Upload exceeds maximum size limit" });
    return;
  }
  if (_error?.status === 400) {
    res.status(400).json({ error: "Malformed request" });
    return;
  }
  log("request_failed");
  res.status(500).json({ error: "Internal server error" });
};
