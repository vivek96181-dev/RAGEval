import { it, expect, vi, afterEach } from "vitest";
import request from "supertest";
import express from "express";
import { coreRoutes } from "../src/routes/core.js";
import { config } from "../src/config/env.js";
const api = request(express().use("/api/core", coreRoutes(config.parse({}))));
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
it("accepts uploads larger than 5 MiB up to configured 25 MiB default", async () => {
  const upstream = vi.fn().mockResolvedValue(Response.json({ characters: 6000000 }));
  vi.stubGlobal("fetch", upstream);
  const sixMib = Buffer.alloc(6 * 1024 * 1024, 65);
  await api
    .post("/api/core/documents?name=large.txt")
    .type("application/octet-stream")
    .send(sixMib)
    .expect(200, { characters: 6000000 });
  expect(upstream.mock.calls[0][1].body.length).toBe(6 * 1024 * 1024);
});
it("forwards binary page render responses and query parameters", async () => {
  const png = Buffer.from([137, 80, 78, 71]);
  const upstream = vi.fn().mockResolvedValue(
    new Response(png, { headers: { "content-type": "image/png" } }),
  );
  vi.stubGlobal("fetch", upstream);
  const res = await api
    .get("/api/core/documents/abc-123/page/2/render?highlight=8%20AM")
    .expect(200);
  expect(res.headers["content-type"]).toContain("image/png");
  expect(upstream.mock.calls[0][0]).toContain(
    "/api/core/documents/abc-123/page/2/render?highlight=8%20AM",
  );
});
it("accepts ~24 MiB near-limit upload and rejects > 25 MiB upload with 413", async () => {
  const upstream = vi.fn().mockResolvedValue(Response.json({ characters: 100 }));
  vi.stubGlobal("fetch", upstream);
  const nearLimit = Buffer.alloc(24 * 1024 * 1024, 65);
  await api
    .post("/api/core/documents?name=near25.pdf")
    .type("application/octet-stream")
    .send(nearLimit)
    .expect(200, { characters: 100 });

  const overLimit = Buffer.alloc(26214401, 65);
  const appWithErrors = express()
    .use("/api/core", coreRoutes(config.parse({})))
    .use(
      (
        err: { status?: number },
        _req: express.Request,
        res: express.Response,
        _next: express.NextFunction,
      ) => {
        void _next;
        res.status(err.status ?? 500).json({ error: "too large" });
      },
    );
  await request(appWithErrors)
    .post("/api/core/documents?name=over.pdf")
    .type("application/octet-stream")
    .send(overLimit)
    .expect(413);
});
