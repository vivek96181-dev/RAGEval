# RAGEval Project Showcase

## Verified Resume Bullet Points

- Built **RAGEval**, a full-stack Retrieval-Augmented Generation (RAG) evaluation and comparison workbench using **React 19, TypeScript, Express 5, MongoDB, Python FastAPI, Qdrant (in-memory), SentenceTransformers (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`), BM25Plus, and local Ollama (`qwen2.5:3b`)**.
- Implemented a reproducible RAG evaluation engine supporting **fixed, recursive, and sentence chunking**, **dense cosine search**, **BM25Plus lexical search**, and **Reciprocal Rank Fusion (RRF, $k=60$)** with content-addressed corpus/dataset SHA-256 versioning so only compatible runs enter side-by-side comparisons.
- Engineered ground-truth span evaluation computing **Precision@K, Recall@K, MRR, nDCG@K, Exact Match, Token F1, separate unanswerable abstention scoring, and monotonic stage latencies** across a 22-question development benchmark and 7-question generation experiment.
- Designed **defense-in-depth multi-tenant isolation**: 8-hour `HS256` JWTs in `HttpOnly`, `SameSite=Strict` cookies with single-session rotation and logout revocation, `scrypt` password hashing, strict browser `Origin` enforcement, per-project `X-Project-Id` ownership verification in Express, `hmac.compare_digest` `X-Service-Key` internal gateway auth, and per-project derived MongoDB databases in FastAPI.
- Added **safe report exports** (PDF via ReportLab with XML escaping, CSV with formula-injection prefix neutralization, and structured JSON) plus resilient document validation (PDF page/repair/encryption checks, UTF-8 decoding, control-character rejection, and 5 MiB size bounds).
- Containerized the 4-service stack (`frontend` Nginx reverse proxy, `backend` Express API, `ai-service` FastAPI, and `mongodb`) with non-root runtime users, loopback-only host port binding, persistent volumes, host-bridged Ollama connectivity (`host.docker.internal`), and a 4-job **GitHub Actions CI** pipeline (lint, unit/integration tests, builds, dependency audits, and Docker Compose smoke tests).

---

## 20 Technical Interview Questions & Answers

### 1. Why separate the Node.js Express backend and the Python FastAPI AI service?
Express handles browser-facing concerns—authentication, session cookies, CORS/Origin validation, rate limiting, project ownership checks, and reverse-proxying—using TypeScript and Mongoose/MongoDB. FastAPI isolates CPU-bound NLP/ML workloads (`sentence-transformers`, `torch`, `rank-bm25`, `qdrant-client`, `pymupdf`, `reportlab`) behind an internal `X-Service-Key` boundary so Python ML libraries stay decoupled from auth and browser gateway logic.

### 2. How does RAGEval enforce cross-user and cross-project isolation?
Users authenticate with Express via an `HttpOnly`, `SameSite=Strict` JWT cookie tied to a single active `session` UUID stored in MongoDB (`accounts`). Every `/api/core` request requires an `X-Project-Id` header, which Express verifies against `{ _id: projectId, owner: email }` in the `projects` collection. Express then forwards the verified `X-Project-Id` and internal `X-Service-Key` to FastAPI, which derives an isolated MongoDB database (`<database>_p_<project_uuid_hex>`). FastAPI also rejects POSTs carrying a browser `Origin` header directly.

### 3. Why does login rotate the `session` UUID inside MongoDB instead of relying on stateless JWT expiration alone?
Storing a `jti` (`session` UUID) in both the JWT and the `accounts` document allows immediate server-side revocation on logout (`session: ""`) and invalidates prior sessions upon new login, preventing stolen or stale 8-hour tokens from remaining active after sign-out.

### 4. How is password hashing implemented in Express?
`backend/src/routes/auth.ts` uses Node's `crypto.scrypt` with a 16-byte random hex salt, 64-byte derived key, `N=131072, r=8, p=1` (`maxmem=192 MiB`), and `crypto.timingSafeEqual` for constant-time digest verification. Even when an email does not exist, a dummy `scrypt` hash runs with a random UUID salt to avoid timing side channels.

### 5. Why use Qdrant in `:memory:` local mode instead of a dedicated Qdrant server container?
RAGEval evaluates configurable chunking strategies (`fixed`, `recursive`, `sentence`), sizes, overlaps, and embedding models (`MiniLM`, `BGE`) across modest single-project corpora (up to 5,000 chunks / 1M characters). Rebuilding an in-memory Qdrant collection keyed by `(project, doc_versions, strategy, size, overlap, embedding)` keeps indexing fast (~1s cold, <1ms cached), avoids persisting redundant vector indices across arbitrary chunking experiments, and simplifies deployment.

### 6. Why does BM25 use `BM25Plus` with `delta=0` instead of `BM25Okapi`?
On small corpora (for example, `field-v1.txt` with 19 chunks or `campus.txt` with 8 chunks), standard Okapi BM25 IDF can become zero or negative when a term appears in more than half of the chunks. `BM25Plus` uses $\log((N + 1) / \text{df})$ which stays strictly positive even for frequent corpus terms, and `delta=0` avoids adding an artificial constant offset to non-zero term frequencies.

### 7. How does Hybrid retrieval combine Dense and BM25 rankings?
Hybrid retrieval computes **Reciprocal Rank Fusion (RRF)** (`fuse()` in `ai-service/app/services/search.py`): for each ranked list (BM25 and Dense), each chunk at 1-based position $p$ receives $1 / (60 + p)$, and scores are summed across lists before taking the top $K$.

### 8. Why is `BAAI/bge-small-en-v1.5` prefixed during query encoding while documents are not?
BGE v1.5 retrieval models are trained asymmetrically for retrieval: short queries use the instruction prefix `"Represent this sentence for searching relevant passages: "` while indexed passages are encoded without a prefix. `Index.rank` applies this prefix conditionally whenever `embedding.startswith("BAAI")`.

### 9. How are ground-truth spans annotated and matched to retrieved chunks?
Dataset items store zero-based character coordinates (`start` inclusive, `end` exclusive) and a relevance `grade` (1–5) referencing a document UUID and SHA-256 version. During evaluation (`ai-service/app/services/metrics.py`), a retrieved chunk is credited for a reference span if it is in the same document and covers at least 50% of the reference span's character range. Each hit can match at most one unmatched reference (highest grade first), and duplicate chunks earn no extra credit.

### 10. How are Precision@K, Recall@K, MRR, and nDCG@K computed?
- **Precision@K**: credited hits divided by $K$ (always dividing by $K$, even if fewer than $K$ hits return).
- **Recall@K**: credited hits divided by total unique reference spans for that question.
- **MRR**: $1 / \text{rank}$ of the first credited hit, or $0$ if none.
- **nDCG@K**: $\sum (2^{\text{grade}} - 1) / \log_2(\text{rank} + 1)$ over credited hits, divided by the ideal DCG of the top $K$ ground-truth grades sorted descending.

### 11. Why is abstention scored separately from retrieval and answer metrics?
Unanswerable questions have zero reference spans, so Precision@K/Recall@K/MRR/nDCG@K are undefined (`null`), and evaluating Exact Match/F1 on `"Insufficient context"` would conflate retrieval/extraction accuracy with refusal behavior. RAGEval scores unanswerable questions separately (`abstention = 1` if `validation == "abstained"`, `0` if `"verified"` or `"rejected"`, `null` if `"unavailable"`).

### 12. What does `"Citation matched"` (`verified`) prove, and what does it NOT prove?
In `ai-service/app/services/rag.py`, `grounded()` checks only that the model returned a non-empty `answer` string, a valid `source` integer passage ID, and that `answer.casefold() in passage["text"].casefold()`. It proves **verbatim substring presence** in the cited chunk—it does **not** prove factual correctness or entity alignment (e.g., in the 7-question generation experiment row 3, asking about *glacier* logs returned `"30 days"` citing the *polar* lab passage).

### 13. Why does RAGEval require matching `dataset_version` and `corpus_version` in `/api/compare`?
Comparing retrieval or generation quality across different corpora or mutated question sets is scientifically invalid. `dataset_version` is the SHA-256 of sorted dataset items, and `corpus_version` is the SHA-256 of ordered `(doc_id, doc_version)` pairs. `comparable()` blocks comparison unless all selected runs are `"completed"` and share identical hashes.

### 14. How does RAGEval handle experiment interruption if the Python worker restarts mid-run?
Background experiments run on a `ThreadPoolExecutor(max_workers=1)` bounded by a semaphore (`BoundedSemaphore(3)`). On the first request to any project database after worker startup, `recover(db)` runs once (guarded by `recovered: set[str]` and `resource_lock`) and transitions any stale `"queued"` or `"running"` experiments to `"interrupted"` with `"Worker restarted. Start a new experiment."`.

### 15. How is CSV formula injection prevented in exported reports?
`safe()` in `ai-service/app/services/reports.py` checks if any string cell starts with `\t` or `\r`, or (after `lstrip()`) starts with `=`, `+`, `-`, `@`, or their full-width Unicode equivalents (`＝`, `＋`, `－`, `＠`), and prepends a single quote (`'`) so spreadsheet apps treat the cell as literal text.

### 16. How does PDF report generation stay safe against untrusted document or question text?
`pdf_report()` normalizes whitespace and escapes all text with `xml.sax.saxutils.escape()` before passing it to ReportLab's `Paragraph` parser, preventing `<tag>` or `&entity;` markup injection or ReportLab XML parser crashes.

### 17. Why does `docker-compose.yml` bind only Nginx on `127.0.0.1` and use `COOKIE_SECURE=false` by default?
Exposing only the frontend Nginx port (`127.0.0.1:8180:8080`) keeps MongoDB, Express, and FastAPI off the host network and enables same-origin `/api/` routing. Because local Docker Compose runs over loopback HTTP rather than HTTPS, `COOKIE_SECURE=false` lets HTTP clients and browsers send the `HttpOnly`, `SameSite=Strict` session cookie while still defaulting to `secure: true` whenever `NODE_ENV=production` is deployed behind TLS without `COOKIE_SECURE=false`.

### 18. How does the `ai-service` container reach host-based Ollama without exposing Ollama to untrusted networks?
Ollama remains bound strictly to `127.0.0.1:11434` on the Windows host (`OLLAMA_HOST` unset). Docker Compose adds `extra_hosts: ["host.docker.internal:host-gateway"]` and configures `OLLAMA_URL=http://host.docker.internal:11434`, which Docker Desktop routes from the container to the host loopback service without exposing port `11434` on `0.0.0.0` or altering firewall rules.

### 19. How does `ai-service` handle `torch` in Docker without pulling multi-gigabyte CUDA libraries?
`ai-service/Dockerfile` installs `torch==2.16.0+cpu` explicitly from `https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`. Because `2.16.0+cpu` satisfies `torch==2.16.0` under PEP 440, `pip` keeps the CPU-only build (~223 MB wheel) and avoids downloading ~3 GB of CUDA/cuDNN runtime packages.

### 20. How does GitHub Actions CI run reliable tests without paid APIs, GPUs, or downloading large model weights?
CI splits into four independent jobs with `contents: read` permissions: Express (ESLint, Vitest with mocked fetch/deps, `tsc`, `npm audit`), Python (Ruff, Pytest with in-process FastAPI and mocked Ollama/encoder calls, `pip-audit`), React (Vitest/jsdom, Vite build, `npm audit`), and Docker Compose smoke tests (`scripts/smoke.mjs`), which verify end-to-end auth, uploads, BM25 retrieval/experiments, JSON/CSV/PDF reports, cross-user 404 isolation, and graceful Ollama-unavailable degradation without needing GPU hardware or HuggingFace downloads.
