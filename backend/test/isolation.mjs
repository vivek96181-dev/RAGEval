// Opt-in integration test. Creates two isolated accounts and small synthetic records.
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
const base = "http://127.0.0.1:8100/api/";
async function client() {
  let cookie = "",
    project = "";
  const credentials = {
    email: randomUUID() + "@example.org",
    password: randomUUID(),
  };
  async function call(
    path,
    data,
    status = 200,
    method = data === undefined ? "GET" : "POST",
    id = project,
  ) {
    const binary = Buffer.isBuffer(data);
    const r = await fetch(base + path, {
      method,
      headers: {
        Cookie: cookie,
        Origin: "http://127.0.0.1:5175",
        "X-Project-Id": id,
        "Content-Type": binary
          ? "application/octet-stream"
          : "application/json",
      },
      body: binary ? data : JSON.stringify(data),
    });
    const result = await r.json();
    assert.equal(
      r.status,
      status,
      path + " " + JSON.stringify(result).slice(0, 100),
    );
    if (r.headers.get("set-cookie") && path !== "auth/logout") {
      assert.match(r.headers.get("set-cookie"), /HttpOnly/);
      cookie = r.headers.get("set-cookie").split(";")[0];
    }
    return result;
  }
  await call("auth/register", credentials);
  await call("auth/logout", {});
  await call("auth/me", undefined, 401);
  await call("auth/login", credentials);
  project = (await call("projects", { name: "Isolation test" }, 201))._id;
  return { call, project };
}
const a = await client(),
  b = await client();
const doc = await a.call(
  "core/documents?name=notes.txt",
  Buffer.from("Personal test document."),
);
const data = await a.call("core/datasets", {
  name: "Isolation",
  items: [
    {
      question: "Which?",
      expected: "Personal",
      spans: [{ document: doc._id, start: 0, end: 8 }],
    },
  ],
});
const job = await a.call(
  "core/experiments",
  { dataset: data._id, config: { method: "bm25" } },
  202,
);
const path = "core/documents/" + doc._id;
for (const [url, body, verb] of [
  [path, undefined, "GET"],
  [path, undefined, "DELETE"],
  [path + "/chunks", {}, "POST"],
  [
    "core/ask",
    { question: "Which?", documents: [doc._id], config: { method: "bm25" } },
    "POST",
  ],
  ["core/experiments", { dataset: data._id, config: {} }, "POST"],
  ...["", "/json", "/csv", "/pdf"].map((ext) => [
    "core/experiments/" + job._id + ext,
    undefined,
    "GET",
  ]),
]) {
  await b.call(url, body, 404, verb, a.project);
  await b.call(url, body, 404, verb);
}
await a.call(path, undefined, 400, "DELETE");
assert.equal((await a.call(path)).text, doc.text);
assert.deepEqual(await b.call("core/datasets"), []);
assert.deepEqual(await b.call("core/experiments"), []);
const removable = await b.call(
  "core/documents?name=a.txt",
  Buffer.from("Delete me"),
);
await b.call("core/documents/" + removable._id, undefined, 200, "DELETE");
console.log(
  "Passed login, logout revocation, project ownership, document CRUD, retrieval, job and export isolation",
);
