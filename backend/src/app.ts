import express from "express";
import { coreRoutes } from "./routes/core.js";
import helmet from "helmet";
import cors from "cors";
import type { Settings } from "./config/env.js";
import { statusRoutes } from "./routes/status.js";
import { errors } from "./middleware/errors.js";
import { log, type Checks } from "./services/dependencies.js";
export function createApp(env: Settings, checks: Checks): express.Express {
  const app = express();
  app.use(helmet(), cors({ origin: env.CORS_ORIGINS }));
  app.use((req, res, next) => {
    res.on("finish", () =>
      log("request", { method: req.method, status: res.statusCode }),
    );
    next();
  });
  app.use("/api", statusRoutes(env.NODE_ENV, checks));
  app.use("/api/core", coreRoutes(env));
  app.use((_req, res) => {
    res.status(404).json({ error: "Not found" });
  });
  app.use(errors);
  return app;
}
