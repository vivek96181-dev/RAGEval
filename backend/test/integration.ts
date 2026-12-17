import assert from "node:assert/strict";
import { config } from "../src/config/env.js";
import { dependencies } from "../src/services/dependencies.js";
const checks = dependencies(config.parse({ ...process.env, NODE_ENV: "test" }));
try {
  assert.equal(await checks.mongodb(), true);
  console.log("rageval_test ping passed");
} finally {
  await checks.close();
}
