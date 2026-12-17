import mongoose from "mongoose";
import { z } from "zod";
import type { Settings } from "../config/env.js";
export interface Checks {
  database?: () => Promise<mongoose.mongo.Db | undefined>;
  mongodb: () => Promise<boolean>;
  ai: () => Promise<boolean>;
}
export function log(event: string, fields: Record<string, unknown> = {}): void {
  console.log(
    JSON.stringify({ time: new Date().toISOString(), event, ...fields }),
  );
}
const health = z.object({
  status: z.literal("ok"),
  name: z.literal("RAGEval AI"),
  version: z.string().min(1),
  models: z.enum(["not_configured", "on_demand"]),
});
export async function checkAI(url: string, timeout = 2000): Promise<boolean> {
  try {
    const response = await fetch(url + "/api/health", {
      signal: AbortSignal.timeout(timeout),
      redirect: "error",
    });
    return response.ok && health.safeParse(await response.json()).success;
  } catch {
    return false;
  }
}
export function dependencies(env: Settings) {
  const connection = mongoose.createConnection();
  connection.on("connected", () => log("mongodb_connected"));
  connection.on("disconnected", () => log("mongodb_disconnected"));
  connection.on("error", () => log("mongodb_error"));
  // Share initial connection attempts across simultaneous readiness requests.
  let pending: Promise<unknown> | undefined;
  async function mongodb(): Promise<boolean> {
    try {
      if (connection.readyState === 0 && !pending) {
        pending = connection
          .openUri(env.MONGODB_URI, {
            dbName:
              env.NODE_ENV === "test"
                ? "rageval_test"
                : env.NODE_ENV === "development"
                  ? "rageval_dev"
                  : undefined,
            serverSelectionTimeoutMS: 2000,
            connectTimeoutMS: 2000,
            socketTimeoutMS: 2000,
          })
          .finally(() => {
            pending = undefined;
          });
      }
      await pending;
      if (connection.readyState !== 1 || !connection.db) return false;
      return (
        (await connection.db.command({ ping: 1 }, { timeoutMS: 2000 })).ok === 1
      );
    } catch {
      return false;
    }
  }
  return {
    database: async () => ((await mongodb()) ? connection.db : undefined),
    mongodb,
    ai: () => checkAI(env.AI_SERVICE_URL),
    close: () => connection.close(),
  };
}
