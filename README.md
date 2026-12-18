# RAGEval

RAGEval is an intelligent **document understanding, automated RAG evaluation, and strategy optimization platform** built with the MERN stack (**MongoDB, Express, React, TypeScript**) and a **Python FastAPI AI service**.

**Normal workflow:** Upload PDF/TXT/Markdown documents (up to 25 MiB) → Automatic page-aware extraction, adaptive chunking, and background indexing → Ask any question in **Smart Workspace** (**Quick Answer** or **Auto Evaluate** across Dense, BM25, and Hybrid) → Inspect the best supported answer, exact PDF page & paragraph citations, visual comparisons, and recommendations. Manual span annotation and custom hyperparameter tuning remain available under **Advanced** controls.

For verified resume highlights and 20 technical interview Q&As, see [docs/showcase.md](docs/showcase.md).

---

## Problem Statement

Evaluating RAG systems manually requires tedious ground-truth span entry, guesswork on chunking parameters, and separate scripts to compare Dense, BM25, and Hybrid pipelines. Moreover, ordinary Top-K retrieval fails on broad whole-document summaries, scanned PDFs fail silently or produce garbled previews, and naive citation checks conflate verbatim substring presence with factual correctness.

RAGEval addresses these challenges by:
- Extracting PDFs page-by-page with header/footer deduplication, scanned-page detection, exact character-to-page mapping, and an interactive **Document Page Viewer**.
- Routing questions automatically across **factual**, **explanation**, **comparison**, **multi-section**, **section summary**, and **whole-document hierarchical summarization**.
- Running **Auto Evaluate** (default Smart Workspace mode) to discover provisional reference evidence, compare **Dense (Qdrant)**, **BM25Plus**, and **Hybrid (RRF)** sequentially using either **Local Ollama** (`qwen2.5:3b`, 100% private local processing) or optional **Groq Cloud** (`openai/gpt-oss-120b` / `openai/gpt-oss-20b` with explicit user consent), assess support and completeness via batched structured judging, persist comparisons in MongoDB, and surface `N/A` transparently whenever metrics cannot be verified.
- Offering one-click **Auto Generate Evaluation Dataset** (`Synthetic / Provisional`) verified against exact extracted text offsets while preserving human-verified benchmarks and project isolation.

---

## Screenshots

| Smart Workspace (Quick Answer) | Interactive PDF Page Viewer |
|---|---|
| ![Quick Answer](docs/smart-quick.png) | ![PDF Page Viewer](docs/smart-viewer.png) |

| Auto Evaluate (Dense · BM25 · Hybrid) | Auto Generate Dataset |
|---|---|
| ![Auto Evaluate](docs/smart-auto-eval.png) | ![Auto Generate Dataset](docs/smart-datasets.png) |

Additional Nexus screenshots: [Overview](docs/docker-overview.png), [Compare](docs/docker-compare.png), [Reports](docs/docker-reports.png), [Service ready](docs/ready.png), [AI outage](docs/outage.png), [Recovery](docs/recovered.png).

---

## Architecture (MERN + Python AI Service)

```text
Browser (Nexus React + TypeScript UI)
   │  Quick Answer · Auto Evaluate · Advanced · PDF Viewer
   ▼  Same-origin HTTP (Docker: http://127.0.0.1:8180)
Nginx (frontend container, non-root, 26 MiB body cap)
   │  /api/*
   ▼
Express 5 Gateway (backend, Node 24 + TypeScript)
   ├── Auth, 8h HttpOnly SameSite=Strict JWT cookie, single-session rotation
   ├── Origin validation on writes, rate limiting, configurable 25 MiB raw cap
   ├── Project ownership check (X-Project-Id against MongoDB projects)
   └── Proxies /api/core/* with X-Service-Key + verified X-Project-Id
          │
          ├──────────────────────────┐
          ▼                          ▼
MongoDB 7.0                  Python 3.11 FastAPI (ai-service)
(accounts, projects,         ├── Page-aware PyMuPDF + GridFS PDF storage
 per-project DBs & GridFS)   ├── Adaptive page-respecting chunking & auto-indexing
                             ├── CPU Embeddings (MiniLM / BGE-small, LRU cache)
                             ├── Qdrant (:memory:) + BM25Plus + RRF
                             ├── Question router & hierarchical summarization
                             ├── Provisional reference discovery & LLM judge
                             ├── Synthetic dataset generator & quote verifier
                             └── Sanitized PDF (ReportLab), CSV, JSON reports
                                    │
                                    ▼  http://127.0.0.1:11434 (local)
                                       http://host.docker.internal:11434 (Docker)
                             Host Ollama (qwen2.5:3b, sequential GPU inference)
```

---

## Ingestion, Adaptive Chunking & Routing Pipeline

1. **Document Ingestion (`ai-service/app/services/documents.py`)**:
   - Configurable **25 MiB** (`26,214,400` bytes) default upload cap across frontend, Express, FastAPI, Nginx, and Docker. Bounded extraction limits: **500 PDF pages**, **2,000,000 extracted characters**, **4,000,000 corpus characters**, **10,000 corpus chunks**.
   - PDFs are processed page-by-page using PyMuPDF block extraction, whitespace normalization, and repetitive header/footer deduplication across multi-page documents.
   - Original PDF bytes are stored in project-isolated **MongoDB GridFS** for the **Document Page Viewer** (`/api/core/documents/{id}/page/{page}/render`), which renders PNG pages with highlighted evidence boxes.
   - Scanned or image-heavy pages are flagged (`scanned_pages`, `needs_ocr`) and use Tesseract OCR automatically if `tesseract` is available, or surface clear warnings; empty/unreadable PDFs are rejected (`ValueError`).
2. **Adaptive Chunking & Auto-Indexing (`ai-service/app/services/search.py`)**:
   - Default `adaptive` strategy (`size=380`, `overlap=60`) preserves page boundaries and paragraph structure without mid-sentence cross-page slices; `"recursive"`, `"sentence"`, and `"fixed"` remain available.
   - Uploads trigger automatic background indexing (`index-status`) with MiniLM and BM25Plus, storing up to 4 indexes in an in-memory LRU cache (`_index_cache`) and checking tokenizer limits (`max_seq_length`) without silent truncation.
3. **Intelligent Question Routing (`ai-service/app/services/router.py`)**:
   - Classifies questions into `factual`, `explanation`, `comparison`, `multi_section`, `section_summary`, or `whole_summary`.
   - `whole_summary` runs **bounded hierarchical summarization** (up to 12 sampled chunks across pages, mapped in bounded batches and reduced to a cited summary) and marks `analysis_scope: "whole_document"`.
   - `comparison` splits comparison clauses into sub-queries and diversifies hits across documents and pages.
4. **Provisional Reference, Auto Evaluation & Synthetic Datasets (`auto_eval.py`, `dataset_gen.py`)**:
   - **Auto Evaluate** runs independent broadened discovery (`k=10` across expanded queries) to construct a clearly badged **Provisional Reference**, then executes Dense, BM25, and Hybrid sequentially on cached indexes + `qwen2.5:3b`, evaluates deterministic + structured judge scores (`N/A` if unavailable), and explains the recommended winner and trade-offs.
   - **Auto Generate Dataset** creates `factual`, `explanation`, `comparison`, `multi_passage`, and `unanswerable` questions, verifies every quote verbatim against extracted text offsets and page numbers, deduplicates items, and saves a `synthetic: true` dataset ready for 1-click 3-strategy benchmarking.

---

## Evaluation Methodology & Citation Disclaimer

Full scoring formulas are defined in [docs/metrics.md](docs/metrics.md) and [docs/documents.md](docs/documents.md).

- **Verified Benchmark Metrics**: Precision@K, Recall@K, MRR, nDCG@K (50% span overlap, graded gains), casefolded Exact Match, Token F1, and separate unanswerable abstention.
- **Provisional / Auto Evaluation Metrics**: Metrics computed without human ground truth are explicitly labeled **Provisional** or **Pseudo-Reference Estimates** (`estimated_evidence_relevance`, `estimated_retrieval_coverage`, `citation_validity`, `claim_support`, `answer_relevance`, `answer_completeness`, `agreement_with_reference`). Unverifiable metrics return `null` (`N/A`) with an explanation—never fabricated numbers or uncalibrated confidence scores.
- **Citation Presence $\neq$ Factual Correctness**: Substring matching (`Citation matched`) proves only case-insensitive verbatim presence inside the cited passage. It does not guarantee entity alignment or factual accuracy. For example, in `docs/nexus/generation.json` row 3, asking about *glacier* logs returned `"30 days"` citing the *polar* lab passage verbatim.

---

## Actual Benchmark & Live Verification Results

> **Scope disclaimer**: Included sample datasets and multi-page PDF checks are small synthetic development benchmarks. They do **not** represent independent held-out evaluation or production-scale model accuracy.

### 1. 22-Question Development Retrieval Benchmark (`Field guide · v1.1`)
Settings: `sentence`, `size=125`, `overlap=12`, `K=3`, `all-MiniLM-L6-v2`, `generation=none` ([dense.json](docs/nexus/dense.json), [bm25.json](docs/nexus/bm25.json), [hybrid.json](docs/nexus/hybrid.json)):

| Method | Precision@3 | Recall@3 | MRR | nDCG@3 | Mean Retrieval (ms) | Job Duration (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Dense (Qdrant + MiniLM) | 0.4035 | 1.0000 | 0.9211 | 0.9417 | 5.817 | 153.97 |
| BM25Plus (`delta=0`) | 0.3860 | 0.9737 | 0.8158 | 0.8394 | 0.124 | 22.60 |
| Hybrid (RRF, $k=60$) | 0.4035 | 1.0000 | 0.8947 | 0.9181 | 6.073 | 162.72 |

### 2. 7-Question Generation Experiment (`Field guide · generation v1.1`)
Settings: `hybrid`, `all-MiniLM-L6-v2`, `qwen2.5:3b` ([generation.json](docs/nexus/generation.json), [CSV](docs/nexus/generation.csv), [PDF](docs/nexus/generation.pdf)):
- Precision@3 `0.4000`, Recall@3 `1.0000`, MRR `0.9000`, nDCG@3 `0.9262`, Exact `0.2000`, Token F1 `0.6143`, Abstention `1.0000` (2/2), Mean Retrieval `6.648 ms`, Mean Generation `274.734 ms`.

### 3. Live Docker + Ollama (`qwen2.5:3b`) Multi-Page & Large PDF Verification
- **Multi-page PDF (4 pages, 191 words)**: Extracted with repeated header stripped, auto-indexed 4 adaptive chunks (`4,421.38 ms` cold).
- **Large PDF (> 5 MiB)**: Uploaded `5,884,030` bytes (5.61 MiB) cleanly through Nginx → Express → FastAPI → GridFS.
- **Factual query**: `"When does Orion observatory open on weekdays?"` → `"8 AM"` (`verified`, page 1, `retrieval_ms: 9.207`, `generation_ms: 492.682`), PNG page highlight rendered.
- **Whole-document summary**: `route: "whole_summary"`, `analysis_scope: "whole_document"`, `4` sampled pages, `3,403.53 ms` (observed 1 model conflation error: `qwen2.5:3b` merged 7 AM visitor centre hours into weekend hours, underscoring why grounded outputs still require user inspection).
- **Comparison**: `"Compare the polar laboratory and glacier laboratory retention periods"` → `route: "comparison"`, `validation: "synthesized"`, `"The polar laboratory retains instrument logs for 30 days, while the glacier laboratory retains instrument logs for 90 days."` (`626.02 ms`).
- **Unanswerable**: `"What is the observatory director's phone number?"` → `abstained` (`"Insufficient context"`, `269.76 ms`).
- **Auto Evaluate (`"Which room houses the lunar archive?"`)**: Dense/BM25/Hybrid all returned `"room 402 in North Hall"` (`claim_support: 1`, `relevance: 1`, `completeness: 1`, `cit_valid: 1`); recommended `HYBRID` (`291.66 ms` total vs `368.6 ms` Dense and `313.4 ms` BM25). Provisional reference abstained (`insufficient`), so pseudo-coverage stayed `N/A`.
- **Auto Dataset + 3-Strategy Batch + Reports**: Generated 6 verified synthetic items (`factual`, `explanation`, `multi_passage`, `unanswerable`), completed 3 batch runs (Dense `1,966.56 ms`, BM25 `1,471.02 ms`, Hybrid `1,628.69 ms`), and exported PDF (`3,425 B`), CSV (`5,424 B`), and JSON reports.

---

## Authentication and Ownership Design

- `crypto.scrypt` password hashing (`N=131072, r=8, p=1`, 16-byte random salt, `timingSafeEqual`).
- 8-hour `HS256` JWT in `HttpOnly`, `SameSite=Strict` cookie (`COOKIE_SECURE=false` for local loopback HTTP in Docker Compose; `true` in TLS production).
- Single-session `jti` rotation on login and immediate revocation on logout.
- Strict `Origin` validation on writes; `X-Project-Id` ownership verification in Express; `hmac.compare_digest` `X-Service-Key` internal authentication + per-project derived MongoDB databases & GridFS buckets in FastAPI.

---

## Docker Quick Start (Recommended)

### Prerequisites
- **Docker Desktop** (or Docker Engine + Compose v2)
- **Node.js 24+** (for `setup.mjs` and smoke tests)
- **Host Ollama** with `qwen2.5:3b` (`ollama pull qwen2.5:3b`) for 100% local processing
- *(Optional)* **Groq Cloud API key** (`GROQ_API_KEY`) for faster cloud inference (`openai/gpt-oss-120b` or `openai/gpt-oss-20b`). Keep the key strictly in ignored `.env` / `ai-service/.env` — never commit it to Git or paste it into source code.

### Safe LLM Provider Configuration (`.env`)
```ini
# Default remains 100% local Ollama; switchable per-query in Smart Workspace
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:3b
GROQ_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=your_groq_api_key_here
LLM_REQUEST_TIMEOUT=45
LLM_MAX_RETRIES=1
GROQ_MAX_REQUESTS_PER_RUN=8
GROQ_MAX_TOKENS_PER_RUN=16000
```
When `GROQ_API_KEY` is omitted, Local Ollama continues operating normally. When Groq Cloud is selected in Smart Workspace, RAGEval displays a consent prompt before sending only selected document excerpts and the user's question externally.

```powershell
# 1. Generate ignored .env, backend/.env, ai-service/.env (or node setup.mjs --docker if backend/.env exists)
node setup.mjs

# 2. Build and start stack (exposes only http://127.0.0.1:8180)
docker compose up -d --build

# 3. One-time embedding model cache warm-up into persistent hf_cache volume
docker compose exec ai-service python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"

# 4. Check readiness
curl http://127.0.0.1:8180/api/ready
```

Stop containers (preserving `mongo_data` and `hf_cache` volumes): `docker compose down`.

---

## Windows Manual Setup (PowerShell & CMD)

```bat
npm.cmd --prefix backend ci
npm.cmd --prefix frontend ci
python -m venv ai-service\.venv
ai-service\.venv\Scripts\python.exe -m pip install -r ai-service\requirements.txt
node setup.mjs
```

**PowerShell** (one line per terminal):
```powershell
Set-Location D:\projects\RAGEval\ai-service; .\.venv\Scripts\python.exe -m app.main
Set-Location D:\projects\RAGEval\backend; npm.cmd run dev
Set-Location D:\projects\RAGEval\frontend; npm.cmd run dev
```

**CMD** (one line per terminal):
```bat
cd /d D:\projects\RAGEval\ai-service && .venv\Scripts\python.exe -m app.main
cd /d D:\projects\RAGEval\backend && npm.cmd run dev
cd /d D:\projects\RAGEval\frontend && npm.cmd run dev
```
Open `http://127.0.0.1:5175`.

---

## API Documentation

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/health`, `/api/ready` | `GET` | Public | Liveness & concurrent MongoDB/AI readiness |
| `/api/auth/register`, `/login`, `/logout`, `/me` | `POST`/`GET` | Public/Cookie | Account lifecycle & owned projects |
| `/api/projects` | `POST` | Cookie | Create isolated project |
| `/api/core/documents` | `GET`/`POST` | Cookie+Project | List or upload file ($\le 25\text{ MiB}$) + start auto-index |
| `/api/core/index-status` | `GET` | Cookie+Project | Current background indexing status |
| `/api/core/documents/{id}` | `GET`/`DELETE` | Cookie+Project | Preview extracted text/stats or delete |
| `/api/core/documents/{id}/page/{p}` | `GET` | Cookie+Project | Fetch page text, offsets & PDF availability |
| `/api/core/documents/{id}/page/{p}/render` | `GET` | Cookie+Project | Render PDF page PNG with optional `?highlight=` |
| `/api/core/documents/{id}/chunks` | `POST` | Cookie+Project | Inspect chunk offsets & token counts |
| `/api/core/providers` | `GET` | Cookie+Project | Safe LLM provider availability & model metadata |
| `/api/core/smart-ask` | `POST` | Cookie+Project | Quick Answer with routing & hierarchical summary |
| `/api/core/auto-evaluate` | `POST` | Cookie+Project | Provisional ref + Dense/BM25/Hybrid + persisted evaluation |
| `/api/core/auto-evaluations` | `GET`/`DELETE` | Cookie+Project | List or delete project-scoped Auto Evaluate comparisons |
| `/api/core/ask` | `POST` | Cookie+Project | Manual retrieval/generation query |
| `/api/core/datasets`, `/datasets/generate` | `GET`/`POST` | Cookie+Project | Save human or auto-generate synthetic dataset |
| `/api/core/experiments`, `/experiments/batch` | `GET`/`POST` | Cookie+Project | Submit single or 3-strategy benchmark (`202`) |
| `/api/core/experiments/{id}/cancel` | `POST` | Cookie+Project | Cancel queued or running experiment |
| `/api/core/experiments/{id}/{pdf\|csv\|json}` | `GET` | Cookie+Project | Download sanitized PDF, CSV, or JSON report |
| `/api/core/compare` | `POST` | Cookie+Project | Compare 2–10 compatible completed runs |

---

## Testing Instructions (83 Automated Tests)

```bat
npm.cmd --prefix backend run lint
npm.cmd --prefix backend test
npm.cmd --prefix backend run build
ai-service\.venv\Scripts\ruff.exe check ai-service
ai-service\.venv\Scripts\python.exe -m pytest ai-service
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

- **Docker smoke tests**: `node scripts/smoke.mjs` (or `$env:SMOKE_DENSE="1"; $env:SMOKE_OLLAMA="1"; node scripts/smoke.mjs` for full local model verification).
- **Live isolation check**: `node backend/test/isolation.mjs`.
- **CI**: [.github/workflows/ci.yml](.github/workflows/ci.yml) runs `backend`, `ai-service`, `frontend`, and `docker-smoke` (`SMOKE_OLLAMA=0`, deterministic BM25 + offline Ollama checks).

---

## Known Limitations & Troubleshooting

- **Small local model (`qwen2.5:3b`)**: Can conflate adjacent facts in multi-fact summaries or abstain conservatively on provisional references; always inspect highlighted source pages.
- **OCR**: Scanned PDF pages are flagged with page numbers; OCR runs only if `tesseract` is installed on PATH.
- **Single-worker queueing**: Background indexing and experiments run sequentially on 1 worker each to fit 16 GB RAM and 6 GB VRAM.
- **Port conflict / Ollama connectivity**: Override `FRONTEND_PORT` in root `.env` if `8180` is busy; keep host Ollama running on `127.0.0.1:11434` (`host.docker.internal:11434` inside containers).
