import { it, expect, vi, afterEach } from "vitest";
import request from "supertest";
import { createApp } from "../src/app.js";
import { config } from "../src/config/env.js";
import { checkAI } from "../src/services/dependencies.js";
const env = config.parse({});
const api = (mongodb = true, ai = true) =>
  request(createApp(env, { mongodb: async () => mongodb, ai: async () => ai }));
afterEach(() => {
  vi.unstubAllGlobals();
});
it("reports process health", async () => {
  await api().get("/api/health").expect(200, {
    status: "ok",
    name: "RAGEval API",
    version: "0.1.0",
    environment: "development",
  });
});
it.each([
  [true, true],
  [false, true],
  [true, false],
  [false, false],
])("checks database %s and AI %s", async (mongodb, ai) => {
  const ready = mongodb && ai;
  await api(mongodb, ai)
    .get("/api/ready")
    .expect(ready ? 200 : 503, { mongodb, ai, ready });
});
it("rejects invalid health data then recovers", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(Response.json({}))
      .mockResolvedValueOnce(
        Response.json({
          name: "RAGEval AI",
          version: "1",
          models: "not_configured",
          status: "ok",
        }),
      ),
  );
  expect(await checkAI(env.AI_SERVICE_URL)).toBe(false);
  expect(await checkAI(env.AI_SERVICE_URL)).toBe(true);
});
it("aborts slow requests", async () => {
  vi.stubGlobal(
    "fetch",
    (_: string, { signal }: RequestInit) =>
      new Promise((_resolve, reject) =>
        signal?.addEventListener("abort", () => reject(signal.reason)),
      ),
  );
  expect(await checkAI(env.AI_SERVICE_URL, 10)).toBe(false);
});
it("rejects unknown routes", async () => {
  await api().get("/missing").expect(404);
});
it("rejects query parameters", async () => {
  await api().get("/api/health?extra=1").expect(400);
});
it("hides errors", async () => {
  await request(
    createApp(env, {
      mongodb: async () => true,
      ai: async () => {
        throw Error("secret");
      },
    }),
  )
    .get("/api/ready")
    .expect(500, { error: "Internal server error" });
});
it("restricts origins", async () => {
  const origin = env.CORS_ORIGINS[0];
  await api()
    .get("/api/health")
    .set("Origin", origin)
    .expect("Access-Control-Allow-Origin", origin);
  expect(
    (await api().get("/api/health").set("Origin", "https://example.org"))
      .headers["access-control-allow-origin"],
  ).toBeUndefined();
});
it.each([
  { PORT: 0 },
  { NODE_ENV: "bad" },
  { MONGODB_URI: "bad" },
  { AI_SERVICE_URL: "bad" },
  { CORS_ORIGINS: "*" },
  { COOKIE_SECURE: "yes" },
  { TRUST_PROXY: -1 },
])("rejects invalid settings %o", (value) => {
  expect(config.safeParse(value).success).toBe(false);
});
