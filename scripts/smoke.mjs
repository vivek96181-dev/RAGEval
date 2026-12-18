import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";

const base = (process.env.SMOKE_URL ?? "http://127.0.0.1:8180").replace(/\/$/, "");
const apiBase = `${base}/api/`;
const runDense = process.env.SMOKE_DENSE === "1";
const smokeOllama = process.env.SMOKE_OLLAMA; // "1" = expect online, "0" = expect offline, unset = verify graceful handling either way

async function createUser(label) {
  let cookie = "";
  let project = "";
  const creds = {
    email: `${label}-${randomUUID()}@example.org`,
    password: randomUUID() + "-Aa1!",
  };

  async function call(path, data, expectedStatus = 200, method, projectId) {
    const verb = method ?? (data === undefined ? "GET" : "POST");
    const binary = Buffer.isBuffer(data);
    const response = await fetch(apiBase + path, {
      method: verb,
      headers: {
        ...(cookie ? { Cookie: cookie } : {}),
        ...(verb !== "GET" ? { Origin: base } : {}),
        ...(projectId ?? project ? { "X-Project-Id": projectId ?? project } : {}),
        ...(data !== undefined
          ? { "Content-Type": binary ? "application/octet-stream" : "application/json" }
          : {}),
      },
      body: data === undefined ? undefined : binary ? data : JSON.stringify(data),
    });
    const text = await response.text();
    assert.equal(
      response.status,
      expectedStatus,
      `${verb} ${path} expected ${expectedStatus}, got ${response.status}: ${text.slice(0, 200)}`,
    );
    if (response.headers.get("set-cookie") && path !== "auth/logout") {
      cookie = response.headers.get("set-cookie").split(";")[0];
    }
    const contentType = response.headers.get("content-type") ?? "";
    return contentType.includes("application/json") ? JSON.parse(text) : text;
  }

  await call("auth/register", creds);
  await call("auth/logout", {});
  await call("auth/me", undefined, 401);
  await call("auth/login", creds);
  const created = await call("projects", { name: `Smoke ${label}` }, 201);
  project = created._id;
  return { call, project };
}

// 1. Frontend & status probes via Nginx same-origin proxy
const htmlRes = await fetch(base + "/");
assert.equal(htmlRes.status, 200);
const html = await htmlRes.text();
assert.match(html, /RAGEval/);

const health = await (await fetch(apiBase + "health")).json();
assert.equal(health.status, "ok");

const readyRes = await fetch(apiBase + "ready");
assert.equal(readyRes.status, 200);
assert.deepEqual(await readyRes.json(), { ready: true, mongodb: true, ai: true });

// 2. Auth, upload, dataset import, BM25 ask & experiment
const userA = await createUser("a");
const userB = await createUser("b");

const campusText = readFileSync("samples/campus.txt");
const doc = await userA.call("core/documents?name=campus.txt", campusText);
assert.ok(doc._id);

const campusJson = JSON.parse(readFileSync("samples/campus.json", "utf8"));
const dataset = await userA.call("core/datasets", campusJson);
assert.ok(dataset._id);

const bm25Ask = await userA.call("core/ask", {
  question: "When does Orion observatory open?",
  config: { method: "bm25", strategy: "sentence", size: 125, overlap: 12, k: 3, generation: "none" },
});
assert.ok(bm25Ask.hits.length > 0);
assert.equal(bm25Ask.validation, "retrieval only");

const smartSummary = await userA.call("core/smart-ask", {
  question: "Summarize the entire document",
  config: { method: "bm25", strategy: "adaptive", size: 380, overlap: 60, k: 5, generation: "none" },
});
assert.equal(smartSummary.route, "whole_summary");
assert.equal(smartSummary.analysis_scope, "whole_document");

const page1 = await userA.call(`core/documents/${doc._id}/page/1`);
assert.equal(page1.page, 1);

const bm25Run = await userA.call(
  "core/experiments",
  {
    dataset: dataset._id,
    config: { method: "bm25", strategy: "sentence", size: 125, overlap: 12, k: 3, generation: "none" },
  },
  202,
);

let completed = bm25Run;
for (let i = 0; i < 30 && ["queued", "running"].includes(completed.status); i++) {
  await new Promise((r) => setTimeout(r, 500));
  completed = await userA.call("core/experiments/" + bm25Run._id);
}
assert.equal(completed.status, "completed");
assert.equal(completed.rows.length, campusJson.items.length);

// 3. Report downloads (JSON, CSV, PDF)
const jsonReport = await userA.call(`core/experiments/${bm25Run._id}/json`);
assert.equal(jsonReport._id, bm25Run._id);
const csvReport = await userA.call(`core/experiments/${bm25Run._id}/csv`);
assert.match(csvReport, /question,expected/);
const pdfReport = await userA.call(`core/experiments/${bm25Run._id}/pdf`);
assert.ok(pdfReport.startsWith("%PDF-"), "PDF report must start with %PDF-");

const unauthPdfRes = await fetch(`${apiBase}core/experiments/${bm25Run._id}/pdf`);
assert.equal(unauthPdfRes.status, 401);

// 4. Cross-user isolation
await userB.call(`core/documents/${doc._id}`, undefined, 404, "GET", userA.project);
await userB.call(`core/documents/${doc._id}`, undefined, 404, "GET");
await userB.call(`core/experiments/${bm25Run._id}/pdf`, undefined, 404);
assert.deepEqual(await userB.call("core/datasets"), []);

// 5. Dense / Hybrid / Compare (when cached embedding models are available)
if (runDense) {
  const denseRun = await userA.call(
    "core/experiments",
    {
      dataset: dataset._id,
      config: {
        method: "dense",
        embedding: "sentence-transformers/all-MiniLM-L6-v2",
        strategy: "sentence",
        size: 125,
        overlap: 12,
        k: 3,
        generation: "none",
      },
    },
    202,
  );
  let denseDone = denseRun;
  for (let i = 0; i < 60 && ["queued", "running"].includes(denseDone.status); i++) {
    await new Promise((r) => setTimeout(r, 500));
    denseDone = await userA.call("core/experiments/" + denseRun._id);
  }
  assert.equal(denseDone.status, "completed");
  const compared = await userA.call("core/compare", [bm25Run._id, denseRun._id]);
  assert.equal(compared.length, 2);
}

// 6. Real Ollama vs graceful Ollama-unavailable check
const ollamaAsk = await userA.call("core/ask", {
  question: "When does Orion observatory open?",
  config: { method: "bm25", strategy: "sentence", size: 125, overlap: 12, k: 3, generation: "qwen2.5:3b" },
});
assert.ok(ollamaAsk.hits.length > 0);
if (smokeOllama === "1") {
  assert.equal(ollamaAsk.validation, "verified");
  assert.equal(ollamaAsk.citation, 1);
} else if (smokeOllama === "0") {
  assert.equal(ollamaAsk.validation, "unavailable");
  assert.match(ollamaAsk.warning, /Ollama unavailable/);
} else {
  assert.ok(["verified", "unavailable"].includes(ollamaAsk.validation));
}

console.log(
  `Smoke checks passed (url=${base}, dense=${runDense}, ollama=${ollamaAsk.validation})`,
);
