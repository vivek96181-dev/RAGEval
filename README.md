# RAGEval

Comparing retrieval-augmented generation systems requires repeatable measurements of retrieval and answer quality. RAGEval runs local retrieval and grounded answer experiments against annotated source spans.

## Architecture and files

- frontend/ contains the React and Tailwind status dashboard, Vite configuration, typed client, hook and jsdom tests. The browser calls Express only.
- backend/ contains the Express app and server, environment schema, routes, controllers, middleware, Mongoose and HTTP checks, and separate unit and integration tests. Express validates the browser origin for writes, bounds uploads and forwards /api/core requests to FastAPI.
- ai-service/ contains FastAPI routes, settings, health schema, app factory and tests. FastAPI owns the document, dataset, experiment and result collections through PyMongo, plus extraction, inference, ranking and scoring.
- docs/ contains verification screenshots. [Sample HTTP requests](samples/health.http) exercise each endpoint independently.
- Each Node service has a package manifest, npm lockfile and TypeScript configuration. Python dependencies are pinned in requirements.txt. Root .gitignore excludes local state.

## Windows installation

Use Node 24 with npm, Python 3.11 with venv, Git and a running local MongoDB Community server on 127.0.0.1 port 27017. Docker and GPU software are optional. Run from the project root in PowerShell or CMD.

```bat
npm.cmd --prefix backend ci
npm.cmd --prefix frontend ci
python -m venv ai-service\.venv
ai-service\.venv\Scripts\python.exe -m pip install -r ai-service\requirements.txt
```

## Configuration

Defaults work without files. Copy each service's .env.example to .env in that directory to override them. Restart after changes. Vite variables are public and embedded at build time.

| Service | Variable | Default and meaning |
|---|---|---|
| backend | PORT | 8100 on loopback |
| backend | NODE_ENV | development, test or production. Development forces rageval_dev and test forces rageval_test. Production uses the URI database. |
| backend | MONGODB_URI | mongodb://127.0.0.1:27017/rageval_dev |
| backend | AI_SERVICE_URL | http://127.0.0.1:8101 |
| backend | CORS_ORIGINS | http://127.0.0.1:5175, accepts comma-separated origins without trailing slashes |
| ai-service | PORT | 8101 on loopback |
| frontend | VITE_API_BASE_URL | http://127.0.0.1:8100/api |

## Start in three terminals

PowerShell, one line per terminal

```powershell
Set-Location D:\projects\RAGEval\ai-service; .\.venv\Scripts\python.exe -m app.main
Set-Location D:\projects\RAGEval\backend; npm.cmd run dev
Set-Location D:\projects\RAGEval\frontend; npm.cmd run dev
```

CMD, one line per terminal

```bat
cd /d D:\projects\RAGEval\ai-service && .venv\Scripts\python.exe -m app.main
cd /d D:\projects\RAGEval\backend && npm.cmd run dev
cd /d D:\projects\RAGEval\frontend && npm.cmd run dev
```

Open http://127.0.0.1:5175 and use Ctrl+C in each terminal to stop.

## Checks

Run from the root in either shell. Supertest uses injected dependencies and mocked fetch. React tests mock fetch. Pytest runs FastAPI in process.

```bat
npm.cmd --prefix backend run lint
npm.cmd --prefix backend test
npm.cmd --prefix backend run build
ai-service\.venv\Scripts\ruff.exe check ai-service
ai-service\.venv\Scripts\python.exe -m pytest ai-service
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

Run `npm.cmd --prefix backend run integration` separately for a real rageval_test ping. A ping does not create collections or prove write permissions.

## API and manual verification

- [ ] GET http://127.0.0.1:8100/api/health returns 200 with status ok, name, version and environment even during dependency outages.
- [ ] GET http://127.0.0.1:8101/api/health returns 200 with status ok, name, version and models set to on_demand.
- [ ] GET http://127.0.0.1:8100/api/ready returns 200 with ready, mongodb and ai all true. Each request checks MongoDB and Python concurrently. An unavailable dependency yields 503 with ready false and the corresponding flag false.
- [ ] Confirm three connected rows in the [dashboard](docs/ready.png). Stop Python and click Recheck. Verify [only Python is unavailable](docs/outage.png) and Express still responds.
- [ ] Restart Python and click Recheck to confirm [recovery](docs/recovered.png).
- [ ] Stop Express and click Recheck. Dependency status should be unknown.


## Core milestone

Use a single API worker. Keep Python MONGODB_URI and DATABASE aligned with the Express MongoDB host and database (rageval_dev by default). Each database represents one project. Set DATABASE=rageval_test when starting Python for isolated integration work. Readiness checks the Express database connection and Python process. Models are optional.

For a fresh installation use the pinned requirements above. Install model weights once from ai-service if missing. The service only loads cached Sentence Transformers weights. These commands download weights and are unnecessary on the verified machine.

```bat
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')"
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5',device='cpu')"
```

For generation, check `ollama list` and start `ollama serve` if needed. Choose an installed model. The verified system uses qwen2.5:3b on 127.0.0.1:11434. Generation defaults to none.

1. In Documents upload [campus.txt](samples/campus.txt) once. Use Preview and Preview chunks. See [source conventions](docs/documents.md).
2. In Datasets import [campus.json](samples/campus.json) and save. For new annotations edit the JSON directly. Unique filenames resolve to immutable UUIDs. On the verified machine both sample records already exist.
3. In Playground try “Which room houses the lunar archive?” Set generation to qwen2.5:3b for cited answers. Evidence is budgeted to 2400 UTF-8 bytes inside a 4096-token context. Only verbatim case-insensitive cited substrings are accepted. No tools are provided to the model. Treat answers as untrusted.
4. In Experiments use sentence windows of 125 characters, overlap 12, K=3. Run dense, BM25 and hybrid separately using the same dataset. A single worker accepts up to three outstanding jobs. Keep the process alive until completion. Interrupted jobs need resubmission.
5. In Results select completed runs with identical corpus and dataset hashes. Inspect questions for evidence, mismatches and optional model opinions. Save the JSON response or download CSV. See [scoring rules](docs/metrics.md), [recorded comparison](docs/benchmark.json) and [generation results](docs/generation.json).

Dense search uses normalized CPU embeddings and Qdrant local in-memory cosine similarity. BM25 uses the BM25Plus implementation with delta zero for positive inverse document frequency on tiny corpora. Hybrid sums reciprocal ranks with constant 60. One index is cached by database, ordered document UUIDs and hashes, model and chunk settings. A cold start or configuration change rebuilds it. Token overflow raises an error. The corpus is capped at one million characters and 5000 chunks. The API schema is available at http://127.0.0.1:8101/docs for reference. Send writes through Express at http://127.0.0.1:8100/api/core.

This local prototype has no authentication, OCR or durable queue. Historical experiments retain retrieved text. Use non-sensitive samples.
