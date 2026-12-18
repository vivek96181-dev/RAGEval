import { config } from "./config/env.js";
import { dependencies, log } from "./services/dependencies.js";
import { createApp } from "./app.js";
const result = config.safeParse(process.env);
if (!result.success) {
  log("invalid_configuration", {
    fields: result.error.issues.map((issue) => issue.path),
  });
  process.exit(1);
}
const env = result.data;
if (!env.JWT_SECRET || !env.SERVICE_KEY)
  throw Error("Configure JWT_SECRET and SERVICE_KEY using setup.mjs");
const checks = dependencies(env);
const server = createApp(env, checks).listen(env.PORT, env.HOST, () =>
  log("listening", { host: env.HOST, port: env.PORT }),
);
function shutdown(): void {
  setTimeout(() => process.exit(1), 8000).unref();
  server.close(() => {
    checks.close().catch(() => {
      log("shutdown_failed");
      process.exitCode = 1;
    });
  });
}
process.once("SIGINT", shutdown);
process.once("SIGTERM", shutdown);
