import { it, expect } from "vitest";
import request from "supertest";
import { createApp } from "../src/app.js";
import { config } from "../src/config/env.js";
import { hash } from "../src/routes/auth.js";
const env = config.parse({});
const api = request(
  createApp(env, { ai: async () => true, mongodb: async () => true }),
);
it("requires signed session", async () => {
  await api.get("/api/core/documents").expect(401);
  await api.get("/api/auth/me").set("Cookie", "rageval=invalid").expect(401);
});
it("rejects missing origin and invalid credentials", async () => {
  await api.post("/api/auth/register").expect(403);
  await api
    .post("/api/auth/register")
    .set("Origin", env.CORS_ORIGINS[0])
    .send({ email: "x", password: "123" })
    .expect(400);
});
it("salts the password hash", async () => {
  expect(await hash("a password", "one")).not.toEqual(
    await hash("a password", "two"),
  );
});
