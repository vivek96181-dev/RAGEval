# RAGEval

RAGEval is a local-first **Retrieval-Augmented Generation (RAG) evaluation and experiment comparison workbench** built with the MERN stack (**MongoDB, Express, React, TypeScript**) and a **Python FastAPI AI service**. It lets you upload documents, annotate span-level ground-truth evaluation datasets, run reproducible retrieval and grounded-extraction experiments across **Dense (Qdrant)**, **BM25Plus**, and **Hybrid (RRF)** pipelines with local **Ollama** inference, compare compatible runs side by side, and export **PDF, CSV, and JSON** reports.

For verified resume highlights and 20 technical interview Q&As, see [docs/showcase.md](docs/showcase.md).

---

## Problem Statement

Evaluating RAG systems in ad-hoc notebooks makes it hard to isolate whether failures come from chunking, retrieval ranking, LLM extraction, or unanswerable prompts. Changing a corpus or editing questions silently invalidates comparisons, while LLM answers that look fluent can cite the wrong passage or hallucinate unsupported facts.

RAGEval solves this by:
- Versioning documents and datasets with **SHA-256 content hashes** and blocking comparisons across mismatched versions.
- Evaluating retrieval against **character-level reference spans** (50% overlap threshold, graded relevance) separately from answer generation and unanswerable abstention.
- Requiring **verbatim substring citations** (`Citation matched`) while keeping subjective LLM-as-judge checks optional and outside aggregate metrics.
- Enforcing **multi-user project isolation** so each account works only within its own projects and derived databases.

---

## Screenshots

| Overview & Metrics | RAG Playground (`qwen2.5:3b`) |
|---|---|
| ![Overview](docs/docker-overview.png) | ![RAG Playground](docs/docker-playground.png) |

| Side-by-Side Comparison | Reports & Exports |
|---|---|
| ![Compare](docs/docker-compare.png) | ![Reports](docs/docker-reports.png) |

Additional Nexus and health-state screenshots are stored in [docs/](docs/ready.png) and [docs/nexus/](docs/nexus/overview.png): [service ready](docs/ready.png), [AI outage](docs/outage.png), [recovery](docs/recovered.png), [documents](docs/nexus/documents.png), [datasets](docs/nexus/datasets.png), [light theme](docs/nexus/light.png), and [mobile layout](docs/nexus/mobile.png).

---

## Architecture (MERN + Python AI Service)

```text
Browser (Nexus React + TypeScript UI)
   │
   │  Same-origin HTTP (Docker: http://127.0.0.1:8180)
   ▼
Nginx (frontend container) ──► serves static Vite bundle
   │  /api/*
   ▼
Express 5 Gateway (backend, Node 24 + TypeScript)
   ├── Auth, 8h HttpOnly SameSite=Strict JWT cookie, single-session tracking
   ├── Origin validation on writes, rate limiting, 5 MiB raw upload cap
   ├── Project ownership check (X-Project-Id against MongoDB projects)
   └── Proxies /api/core/* with X-Service-Key + verified X-Project-Id
          │
          ├──────────────────────────┐
          ▼                          ▼
MongoDB 7.0                  Python 3.11 FastAPI (ai-service)
(accounts, projects,         ├── Document extraction (PyMuPDF / UTF-8)
 per-project DBs)            ├── Chunking (fixed / recursive / sentence)
                             ├── CPU Embeddings (MiniLM / BGE-small)
                             ├── Qdrant (:memory:) + BM25Plus + RRF
                             ├── Grounded prompting & evaluation engine
                             └── PDF (ReportLab), CSV, JSON reports
                                    │
                                    ▼  http://127.0.0.1:11434 (local)
                                       http://host.docker.internal:11434 (Docker)
                             Host Ollama (qwen2.5:3b)
```

### Directory Layout

- `frontend/` — React 19 + TypeScript Nexus UI, Vite config, Nginx reverse-proxy config, Dockerfile, Vitest/jsdom tests.
- `backend/` — Express 5 API gateway, Zod env config, JWT/scrypt auth, project isolation, Mongoose readiness checks, Dockerfile, Vitest/Supertest tests.
- `ai-service/` — FastAPI core routes, document/dataset/search/rag/metrics/experiment/report services, Dockerfile, Pytest + Ruff tests.
- `samples/` — Sample corpora (`campus.txt`, `field-v1.txt`) and annotated datasets (`campus.json`, `field-v1.json`, `generation-v1.json`).
- `scripts/smoke.mjs` — End-to-end HTTP smoke check script used for Docker and CI verification.
- `docs/` — Scoring contract ([docs/metrics.md](docs/metrics.md)), coordinate rules ([docs/documents.md](docs/documents.md)), showcase ([docs/showcase.md](docs/showcase.md)), benchmark JSON/CSV/PDF snapshots, and screenshots.

---

## RAG Pipeline

1. **Extraction & Validation (`ai-service/app/services/documents.py`)**:
   - Accepts `.txt`, `.md`, `.markdown`, and `.pdf` uploads up to **5 MiB** (`5,242,880` bytes), **200 PDF pages**, and **500,000 extracted characters**.
   - Rejects encrypted, repaired, or unreadable PDFs, invalid UTF-8, empty files, and binary control characters (`\x00-\x08`, `\x0e-\x1f`). Original binaries are discarded after storing canonical extracted text and its SHA-256 hash. OCR is not included.
2. **Chunking (`split`)**:
   - `fixed`: advances strictly by `size - overlap` Unicode code points.
   - `sentence`: splits on sentence-ending punctuation (`(?<=[.!?])\s+`) when progress past `overlap` is possible.
   - `recursive`: prefers paragraph (`\n\n`), newline (`\n`), sentence, then whitespace boundaries before falling back to a fixed cut.
   - Corpora are capped at **1,000,000 characters** and **5,000 chunks**.
3. **Embeddings & Indexing (`ai-service/app/services/search.py`)**:
   - Supports `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` running on **CPU** (`local_files_only=True`, `normalize_embeddings=True`, `torch.set_num_threads(4)`).
   - Validates chunk and query token lengths against `model.max_seq_length` before encoding.
   - Builds a **Qdrant `:memory:`** cosine collection alongside a **BM25Plus** index (`delta=0` to keep IDF positive on small corpora). One index is cached in memory per `(project, document_versions, strategy, size, overlap, embedding)`.
4. **Retrieval & Fusion**:
   - `dense`: Qdrant cosine top-$K$ (prepends the standard BGE retrieval instruction to queries when using `BAAI/*`).
   - `bm25`: BM25Plus positive-score top-$K$.
   - `hybrid`: **Reciprocal Rank Fusion (RRF)** summing $1 / (60 + \text{rank})$ across BM25 and Dense lists.
5. **Grounded Extraction & Citation Check (`ai-service/app/services/rag.py`)**:
   - Packs retrieved chunks into JSON context up to a conservative **2,400 UTF-8 byte** budget.
   - Prompts Ollama (`format: "json"`, `temperature: 0`, `seed: 42`, `think: false`) to copy only the shortest verbatim answer and passage `source` ID, or return `{"answer":"","source":0}` when unanswerable.
   - Verifies whether `answer.casefold()` appears verbatim in the cited passage (`verified` / `Citation matched`, `abstained`, `rejected`, or `unavailable` if Ollama fails).

---

## Evaluation Methodology

Full scoring definitions are documented in [docs/metrics.md](docs/metrics.md) and [docs/documents.md](docs/documents.md).

- **Span Matching**: A retrieved chunk is credited for a ground-truth span if it comes from the same document and covers **$\ge 50\%$** of the reference span's characters. Each hit matches at most one unmatched reference (highest grade first). Duplicate chunks earn no extra credit.
- **Retrieval Metrics**: **Precision@K** (divides by $K$), **Recall@K**, **MRR**, and **nDCG@K** (grades 1–5).
- **Answer Metrics**: Casefolded Unicode-word **Exact Match (EM)** and **Token F1** over answerable questions.
- **Abstention**: Scored separately on unanswerable questions (`1` for deliberate abstention, `0` if answered or rejected, `null` if Ollama was unavailable).
- **Aggregation & Compatibility**: Macro means weight questions equally and exclude `null`s. Comparisons in `/api/core/compare` require `"completed"` status and identical `dataset_version` and `corpus_version` hashes.
- **Important Caveat — Citation Presence $\neq$ Factual Correctness**: Citation matching checks *case-insensitive verbatim substring containment* in the cited passage. It does **not** verify entity alignment or factual correctness. For example, in the 7-question generation experiment (`docs/nexus/generation.json`, row 3), asking *"How long are glacier instrument records kept?"* returned `"30 days"` citing passage 3 (*"The polar laboratory retains instrument logs for 30 days"*). Because `"30 days"` appeared verbatim in passage 3, the citation matched even though the answer belonged to the *polar* lab rather than the *glacier* lab (`"90 days"`).

---

## Actual Benchmark Results (Development Corpus)

> **Scope disclaimer**: Both experiments below use synthetic corpora (`samples/field-v1.txt`) created as development checks. They are **not** an independent held-out evaluation and do **not** represent production-scale or general-domain model performance.

### 1. 22-Question Development Retrieval Benchmark (`Field guide · v1.1`)

Source: [samples/field-v1.txt](samples/field-v1.txt), [samples/field-v1.json](samples/field-v1.json) (19 answerable + 3 unanswerable questions).  
Settings: `sentence` chunking, `size=125`, `overlap=12`, `K=3`, `all-MiniLM-L6-v2`, `generation=none`.  
Recorded snapshots: [dense.json](docs/nexus/dense.json), [bm25.json](docs/nexus/bm25.json), [hybrid.json](docs/nexus/hybrid.json).

| Method | Precision@3 | Recall@3 | MRR | nDCG@3 | Mean Retrieval (ms) | Job Duration (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Dense (Qdrant + MiniLM) | 0.4035 | 1.0000 | 0.9211 | 0.9417 | 5.817 | 153.97 |
| BM25Plus (`delta=0`) | 0.3860 | 0.9737 | 0.8158 | 0.8394 | 0.124 | 22.60 |
| Hybrid (RRF, $k=60$) | 0.4035 | 1.0000 | 0.8947 | 0.9181 | 6.073 | 162.72 |

### 2. 7-Question Generation Experiment (`Field guide · generation v1.1`)

Source: [samples/generation-v1.json](samples/generation-v1.json) (5 answerable + 2 unanswerable questions).  
Settings: `sentence` chunking, `size=125`, `overlap=12`, `K=3`, `all-MiniLM-L6-v2`, `hybrid`, `generation=qwen2.5:3b`.  
Recorded snapshot: [generation.json](docs/nexus/generation.json) ([CSV](docs/nexus/generation.csv), [PDF](docs/nexus/generation.pdf)).

| Metric | Value | Notes |
|---|---:|---|
| Precision@3 / Recall@3 | 0.4000 / 1.0000 | 5 answerable questions |
| MRR / nDCG@3 | 0.9000 / 0.9262 | 5 answerable questions |
| Exact Match / Token F1 | 0.2000 / 0.6143 | 1/5 exact (`8 AM`), partial phrase/entity errors on others |
| Abstention | 1.0000 | 2/2 unanswerable questions abstained cleanly |
| Mean Retrieval / Generation / Total | 6.648 / 274.734 / 281.434 ms | Job duration: 1,979.41 ms |

---

## Authentication and Ownership Design

- **Password storage**: `crypto.scrypt` (`N=131072, r=8, p=1`, 16-byte random salt, 64-byte digest) compared via `timingSafeEqual` (including dummy hashing for unknown emails).
- **Session cookies**: Express issues an 8-hour `HS256` JWT inside an `HttpOnly`, `SameSite=Strict` cookie (`path=/api`). Production mode defaults `Secure=true`; local Docker Compose over loopback HTTP sets `COOKIE_SECURE=false` explicitly (set `COOKIE_SECURE=true` when terminating TLS in front of Nginx).
- **Single-session rotation & revocation**: Login rotates the `jti` session UUID in MongoDB `accounts`; `POST /api/auth/logout` clears it so revoked cookies are immediately rejected (`401`).
- **CSRF / Origin check**: All non-GET requests to `/api/auth`, `/api/projects`, and `/api/core` must match `CORS_ORIGINS`.
- **Project isolation**: Express verifies `X-Project-Id` belongs to `{ _id, owner: email }` before forwarding to FastAPI with `X-Service-Key` (`>= 48` chars, verified via `hmac.compare_digest`). FastAPI derives a separate MongoDB database per project UUID (`<database>_p_<uuid_hex>`) and rejects requests carrying browser `Origin` headers.

---

## Docker Quick Start (Recommended)

### Prerequisites
- **Docker Desktop** (or Docker Engine + Compose v2)
- **Node.js 24+** (only needed once to run `setup.mjs` and optional smoke tests)
- **Ollama** installed on the host with `qwen2.5:3b` pulled (optional; retrieval works without Ollama)

### 1. Generate local environment secrets
From the repository root:

```powershell
# PowerShell or CMD (creates ignored .env, backend/.env, ai-service/.env)
node setup.mjs
```

If `backend/.env` and `ai-service/.env` already exist from manual setup, create only the root `.env`:

```powershell
node setup.mjs --docker
```

### 2. Build and start the stack

```powershell
docker compose up -d --build
```

Only the Nginx frontend port is exposed on loopback by default: **`http://127.0.0.1:8180`**. MongoDB (`27017`), Express (`8100`), and FastAPI (`8101`) remain internal to the Docker network.

### 3. Populate embedding models into the persistent `hf_cache` volume (one-time)
Because the `ai-service` container keeps `local_files_only=True` and never bakes weights into Docker images, warm the `hf_cache` volume once:

```powershell
docker compose exec ai-service python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"
```

Wait—since `SentenceTransformer` in `app/services/search.py` uses `local_files_only=True` at query time, the command above downloads them into `HF_HOME` (`/home/appuser/.cache/huggingface`) once, after which `ai-service` loads them offline across restarts and `docker compose down`/`up` cycles.

### 4. Verify health and stop

```powershell
# Check container health and readiness
docker compose ps
curl http://127.0.0.1:8180/api/ready

# Stop containers (preserves mongo_data and hf_cache volumes)
docker compose down
```

---

## Windows Manual Setup (PowerShell & CMD)

### Prerequisites
- Node.js 24, Python 3.11, Git, MongoDB Community Server on `127.0.0.1:27017`, and Ollama on `127.0.0.1:11434`.

### Install dependencies & secrets

```bat
npm.cmd --prefix backend ci
npm.cmd --prefix frontend ci
python -m venv ai-service\.venv
ai-service\.venv\Scripts\python.exe -m pip install -r ai-service\requirements.txt
node setup.mjs
```

Pre-download the local embedding models (once, if not already cached):

```bat
ai-service\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"
ai-service\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"
```

### Start commands (three terminals)

**PowerShell** (one command per terminal):
```powershell
Set-Location D:\projects\RAGEval\ai-service; .\.venv\Scripts\python.exe -m app.main
Set-Location D:\projects\RAGEval\backend; npm.cmd run dev
Set-Location D:\projects\RAGEval\frontend; npm.cmd run dev
```

**CMD** (one command per terminal):
```bat
cd /d D:\projects\RAGEval\ai-service && .venv\Scripts\python.exe -m app.main
cd /d D:\projects\RAGEval\backend && npm.cmd run dev
cd /d D:\projects\RAGEval\frontend && npm.cmd run dev
```

Open **`http://127.0.0.1:5175`** in your browser.

---

## Ollama Setup (Host-Based Reuse)

RAGEval reuses Ollama running on the host rather than duplicating multi-gigabyte model weights inside a container.

1. Verify `qwen2.5:3b` is installed (`ollama list`); pull if missing:
   ```bat
   ollama pull qwen2.5:3b
   ```
2. Ensure Ollama is running (`ollama serve` if not already running as a desktop service). By default Ollama listens on `127.0.0.1:11434`—**keep it on loopback** (`127.0.0.1`), do **not** bind Ollama to `0.0.0.0` on untrusted networks.
3. In Docker Compose on Windows/macOS Docker Desktop (and Linux with `host-gateway`), `ai-service` connects via `OLLAMA_URL=http://host.docker.internal:11434`.
4. If Ollama is stopped or a requested model is missing, retrieval still succeeds and returns passages alongside `validation: "unavailable"` and a clear warning (`"Ollama unavailable, timed out or returned invalid output. Check ollama list for <model>"`).

---

## API Documentation

All browser requests go through Nginx/Express at `/api/*` (same-origin `/api` in Docker, `http://127.0.0.1:8100/api` in manual dev). Protected `/api/core/*` endpoints require a valid session cookie, matching `Origin` on writes, and `X-Project-Id`.

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/health` | `GET` | Public | Express process liveness (`status: "ok"`) |
| `/api/ready` | `GET` | Public | Concurrent MongoDB + FastAPI readiness (`200` / `503`) |
| `/api/auth/register` | `POST` | Public | Register account (`email`, `password` 12–128 chars), sets cookie |
| `/api/auth/login` | `POST` | Public | Sign in, rotates active session UUID, sets cookie |
| `/api/auth/logout` | `POST` | Cookie | Revokes active session UUID and clears cookie |
| `/api/auth/me` | `GET` | Cookie | Returns signed-in `email` and owned `projects` |
| `/api/projects` | `POST` | Cookie | Creates a new project (`name` 1–70 chars) |
| `/api/core/documents` | `GET` | Cookie + Project | Lists project document metadata |
| `/api/core/documents?name=...` | `POST` | Cookie + Project | Uploads raw `application/octet-stream` (`.txt`, `.md`, `.pdf`, $\le 5\text{ MiB}$) |
| `/api/core/documents/{id}` | `GET` / `DELETE` | Cookie + Project | Reads extracted text or deletes unreferenced document |
| `/api/core/documents/{id}/chunks` | `POST` | Cookie + Project | Previews chunks and encoder token counts |
| `/api/core/ask` | `POST` | Cookie + Project | Runs single-question retrieval + optional Ollama extraction |
| `/api/core/datasets` | `GET` / `POST` | Cookie + Project | Lists or validates & saves versioned span datasets |
| `/api/core/experiments` | `GET` / `POST` | Cookie + Project | Lists runs or queues background evaluation job (`202`) |
| `/api/core/experiments/{id}` | `GET` | Cookie + Project | Fetches experiment summary and per-question rows |
| `/api/core/experiments/{id}/{pdf\|csv\|json}` | `GET` | Cookie + Project | Downloads sanitized PDF, CSV, or JSON report |
| `/api/core/experiments/{id}/judge/{n}` | `POST` | Cookie + Project | Optional local LLM support opinion (`faithfulness`) |
| `/api/core/compare` | `POST` | Cookie + Project | Validates 2–10 completed compatible runs |

---

## Testing Instructions

### Unit, Lint & Build Checks (66 tests)

```bat
npm.cmd --prefix backend run lint
npm.cmd --prefix backend test
npm.cmd --prefix backend run build
ai-service\.venv\Scripts\ruff.exe check ai-service
ai-service\.venv\Scripts\python.exe -m pytest ai-service
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

### Integration & Docker Smoke Tests

- **MongoDB test DB ping**: `npm.cmd --prefix backend run integration`
- **Live cross-user isolation (manual dev)**: `node backend/test/isolation.mjs`
- **Docker smoke suite (CI-equivalent BM25 + offline Ollama check)**:
  ```bat
  node scripts/smoke.mjs
  ```
- **Docker full local verification (with cached embeddings & host Ollama)**:
  ```powershell
  $env:SMOKE_DENSE="1"; $env:SMOKE_OLLAMA="1"; node scripts/smoke.mjs
  ```

CI runs automatically via [.github/workflows/ci.yml](.github/workflows/ci.yml) across four independent jobs (`backend`, `ai-service`, `frontend`, `docker-smoke`). Note that CI `docker-smoke` tests BM25 retrieval and graceful Ollama-unavailable degradation using deterministic fixtures without GPUs or large model downloads, whereas real Dense/Hybrid + `qwen2.5:3b` verification is run locally.

---

## Known Limitations

- **Synthetic benchmark scope**: Included datasets (`campus.json`, `field-v1.json`, `generation-v1.json`) are small synthetic development benchmarks; they do not establish production-scale accuracy or latency.
- **Extractive citation verification**: Substring matching confirms verbatim presence in the cited passage only; it cannot verify semantic correctness or multi-passage synthesis.
- **No OCR**: Scanned/image-only PDFs fail extraction (`"Expected readable text up to 500000 characters. OCR unavailable"`).
- **Single-worker queueing**: `ai-service` processes experiments with `ThreadPoolExecutor(max_workers=1)` and `BoundedSemaphore(3)`; worker restarts mark in-flight jobs `"interrupted"` rather than resuming them.
- **Corpus caps**: Max 1,000,000 characters and 5,000 chunks per project corpus; in-memory Qdrant index rebuilds on cold start or configuration change.
- **Local HTTP cookies**: `docker-compose.yml` sets `COOKIE_SECURE=false` for local loopback HTTP; place Nginx behind HTTPS and set `COOKIE_SECURE=true` before any non-loopback deployment.

---

## Troubleshooting

| Symptom | Cause / Resolution |
|---|---|
| `Embedding model unavailable` | Seed `hf_cache` (Docker) or run the `SentenceTransformer(...)` download commands above so `all-MiniLM-L6-v2` and `bge-small-en-v1.5` exist in `HF_HOME`. |
| `Ollama unavailable, timed out...` | Verify `ollama serve` is running on the host and `ollama list` includes `qwen2.5:3b`. In Docker, verify `OLLAMA_URL=http://host.docker.internal:11434`. |
| Port `8180` or `8080` bind error on Windows | Change `FRONTEND_PORT` and `CORS_ORIGINS` in root `.env` to a free port not in `netsh interface ipv4 show excludedportrange protocol=tcp`. |
| Login succeeds locally over HTTP, cookie ignored over non-loopback HTTP | `SameSite=Strict` + `Secure` rules apply in production. Keep `COOKIE_SECURE=false` only on loopback HTTP; use HTTPS with `COOKIE_SECURE=true` elsewhere. |
| Experiment stuck or marked `interrupted` | `ai-service` restarted while the job was queued/running. Submit a new experiment run. |
| Docker Hub DNS intermittent failure | Retry `docker compose build` or check Docker Desktop DNS settings; **do not** delete existing images or volumes. |
