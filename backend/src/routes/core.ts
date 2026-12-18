import express, { Router } from "express";
import type { Settings } from "../config/env.js";

export function coreRoutes(env: Settings): Router {
  const router = Router();
  router.use(
    express.raw({
      type: () => true,
      limit: env.MAX_UPLOAD_BYTES,
      inflate: false,
    }),
  );
  router.use(async (req, res) => {
    if (
      !["GET", "POST", "DELETE"].includes(req.method) ||
      !/^\/[a-z0-9/-]+$/.test(req.path)
    ) {
      res.sendStatus(404);
      return;
    }
    if (
      req.method !== "GET" &&
      req.headers.origin &&
      !env.CORS_ORIGINS.includes(req.headers.origin)
    ) {
      res.sendStatus(403);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), env.AI_REQUEST_TIMEOUT_MS);
    const onClose = () => {
      if (!res.writableEnded) controller.abort();
    };
    res.on("close", onClose);
    try {
      const upstream = await fetch(env.AI_SERVICE_URL + "/api/core" + req.url, {
        method: req.method,
        body: req.method === "POST" ? req.body : undefined,
        headers: {
          "X-Service-Key": env.SERVICE_KEY!,
          "X-Project-Id": res.locals.project,
          "Content-Type": req.get("content-type") ?? "application/json",
        },
        redirect: "error",
        signal: controller.signal,
      });
      const body = await upstream.arrayBuffer();
      const disposition = upstream.headers.get("content-disposition");
      if (disposition) res.set("content-disposition", disposition);
      res
        .status(upstream.status)
        .type(upstream.headers.get("content-type") ?? "application/json")
        .send(Buffer.from(body));
    } catch {
      if (!res.writableEnded && !controller.signal.aborted) {
        res.status(503).json({ error: "AI service unavailable or timed out" });
      }
    } finally {
      clearTimeout(timer);
      res.off("close", onClose);
    }
  });
  return router;
}
