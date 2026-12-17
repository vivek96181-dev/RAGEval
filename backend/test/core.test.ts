import { it, expect, vi, afterEach } from "vitest";
import request from "supertest";
import { createApp } from "../src/app.js";
import { config } from "../src/config/env.js";
const api = request(
  createApp(config.parse({}), {
    mongodb: async () => true,
    ai: async () => true,
  }),
);
afterEach(() => {
  vi.unstubAllGlobals();
});
it("forwards binary uploads unchanged", async () => {
  const upstream = vi.fn().mockResolvedValue(Response.json({ characters: 3 }));
  vi.stubGlobal("fetch", upstream);
  await api
    .post("/api/core/documents?name=x.txt")
    .type("application/octet-stream")
    .send(Buffer.from("abc"))
    .expect(200, { characters: 3 });
  expect(upstream.mock.calls[0][1].body.toString()).toBe("abc");
});
it("rejects cross-origin writes", async () => {
  await api
    .post("/api/core/documents")
    .set("Origin", "https://example.com")
    .expect(403);
});
it("handles an offline worker", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(Error("private")));
  await api
    .get("/api/core/documents")
    .expect(503, { error: "AI service unavailable or timed out" });
});
