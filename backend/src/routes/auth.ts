import express, { Router } from "express";
import { rateLimit } from "express-rate-limit";
import { randomBytes, randomUUID, scrypt, timingSafeEqual } from "node:crypto";
import { SignJWT, jwtVerify } from "jose";
import { z } from "zod";
import type { Settings } from "../config/env.js";
import type { Checks } from "../services/dependencies.js";
import { coreRoutes } from "./core.js";

const credentials = z.object({
  email: z.email().max(254).toLowerCase(),
  password: z.string().min(12).max(128),
});
export function hash(password: string, salt: string): Promise<Buffer> {
  return new Promise((resolve, reject) =>
    scrypt(
      password,
      salt,
      64,
      { N: 131072, r: 8, p: 1, maxmem: 192 * 1024 * 1024 },
      (err, key) => (err ? reject(err) : resolve(key)),
    ),
  );
}
interface User {
  _id: string;
  salt: string;
  digest: string;
  session: string;
}
interface Project {
  _id: string;
  name: string;
  owner: string;
}
export function protectedRoutes(env: Settings, checks: Checks) {
  const router = Router();
  const key = new TextEncoder().encode(env.JWT_SECRET);
  const cookie = {
    httpOnly: true,
    sameSite: "strict" as const,
    secure: env.COOKIE_SECURE
      ? env.COOKIE_SECURE === "true"
      : env.NODE_ENV === "production",
    path: "/api",
  };
  router.use((req, res, next) => {
    if (!/^\/(auth|projects|core)(\/|$)/.test(req.path)) {
      next("router");
      return;
    }
    res.set("Cache-Control", "no-store");
    if (
      req.method !== "GET" &&
      !env.CORS_ORIGINS.includes(req.headers.origin ?? "")
    ) {
      res.status(403).json({ error: "Untrusted origin" });
      return;
    }
    next();
  });
  router.use(["/auth", "/projects"], express.json({ limit: "16kb" }));
  router.post(
    ["/auth/register", "/auth/login"],
    rateLimit({
      windowMs: 60000,
      limit: 15,
      message: { error: "Too many attempts. Retry in one minute." },
    }),
    async (req, res) => {
      const parsed = credentials.safeParse(req.body);
      if (!parsed.success) {
        res
          .status(400)
          .json({
            error: "Enter a valid email and 12–128 character password.",
          });
        return;
      }
      const { email, password } = parsed.data;
      const db = await checks.database?.();
      if (!db) {
        res.status(503).json({ error: "Database unavailable" });
        return;
      }
      const users = db.collection<User>("accounts");
      const session = randomUUID();
      if (req.path === "/auth/register") {
        const salt = randomBytes(16).toString("hex");
        const digest = (await hash(password, salt)).toString("hex");
        try {
          await users.insertOne({ _id: email, salt, digest, session });
        } catch (error) {
          if ((error as { code?: number }).code !== 11000) throw error;
          res.status(409).json({ error: "Account already exists" });
          return;
        }
      } else {
        const user = await users.findOne({ _id: email });
        const actual = await hash(password, user?.salt ?? randomUUID());
        if (
          !user ||
          !timingSafeEqual(actual, Buffer.from(user.digest, "hex"))
        ) {
          res.status(401).json({ error: "Invalid credentials" });
          return;
        }
        await users.updateOne({ _id: email }, { $set: { session } });
      }
      const token = await new SignJWT({})
        .setProtectedHeader({ alg: "HS256" })
        .setSubject(email)
        .setJti(session)
        .setIssuedAt()
        .setExpirationTime("8h")
        .sign(key);
      res
        .cookie("rageval", token, { ...cookie, maxAge: 28800000 })
        .json({ email });
    },
  );
  router.use(async (req, res, next) => {
    const token = req.headers.cookie?.match(/(?:^|;\s*)rageval=([^;]+)/)?.[1];
    const verified = token
      ? await jwtVerify(token, key, {
          algorithms: ["HS256"],
          requiredClaims: ["exp", "sub", "jti"],
        }).catch(() => null)
      : null;
    if (!verified) {
      res.status(401).json({ error: "Sign in required" });
      return;
    }
    const db = await checks.database?.();
    if (!db) {
      res.status(503).json({ error: "Database unavailable" });
      return;
    }
    const users = db.collection<User>("accounts");
    const { _id, session } = {
      _id: verified.payload.sub!,
      session: verified.payload.jti!,
    };
    if (!(await users.findOne({ _id, session }))) {
      res.status(401).json({ error: "Session expired" });
      return;
    }
    if (req.path === "/auth/logout" && req.method === "POST") {
      await users.updateOne({ _id, session }, { $set: { session: "" } });
      res.clearCookie("rageval", cookie).json({ ok: true });
      return;
    }
    const projects = db.collection<Project>("projects");
    if (req.path === "/auth/me" && req.method === "GET") {
      res.json({
        email: _id,
        projects: await projects
          .find({ owner: _id }, { projection: { owner: 0 } })
          .toArray(),
      });
      return;
    }
    if (req.path === "/projects" && req.method === "POST") {
      const name = z.string().trim().min(1).max(70).safeParse(req.body?.name);
      if (!name.success) {
        res
          .status(400)
          .json({ error: "Provide a project name (1–70 characters)" });
        return;
      }
      const project = { _id: randomUUID(), name: name.data };
      await projects.insertOne({ ...project, owner: _id });
      res.status(201).json(project);
      return;
    }
    const id = req.get("x-project-id");
    if (!id || !(await projects.findOne({ _id: id, owner: _id }))) {
      res.status(404).json({ error: "Project not found" });
      return;
    }
    res.locals.project = id;
    next();
  });
  router.use("/core", coreRoutes(env));
  return router;
}
