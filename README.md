# RAGEval

Comparing retrieval-augmented generation systems requires repeatable measurements of retrieval and answer quality. RAGEval runs local retrieval and grounded answer experiments against annotated source spans.

## Architecture and files

- frontend/ contains the Nexus React workspace and service status, Vite configuration, typed client, hook and jsdom tests. The browser calls Express only.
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

On a fresh checkout run `node setup.mjs` once from the root. This creates ignored backend/.env and ai-service/.env files without replacing existing files. These are already configured on the verified workstation. For manual setup generate two independent 48-byte random hex keys. Put JWT_SECRET in backend/.env and the same SERVICE_KEY in both files. Never put secrets in Vite. Restart after changes. Vite variables are public and embedded at build time.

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

Use a single API worker. Keep Python MONGODB_URI and DATABASE aligned with the Express MongoDB host and database (rageval_dev by default). Express stores accounts and project ownership in the base database. Python uses one derived database per authorized project. Set DATABASE=rageval_test when starting Python for isolated integration work. Readiness checks the Express database connection and Python process. Models are optional.

For a fresh installation use the pinned requirements above. Install model weights once from ai-service if missing. The service only loads cached Sentence Transformers weights. These commands download weights and are unnecessary on the verified machine.

```bat
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')"
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5',device='cpu')"
```

For generation, check `ollama list` and start `ollama serve` if needed. Choose an installed model. The verified system uses qwen2.5:3b on 127.0.0.1:11434. Generation defaults to none.

## Nexus workflow

1. Open http://127.0.0.1:5175 (the default trusted origin). Register with an email and a password of 12 to 128 characters. Create a project. Use the plus button to add another project.
2. In Documents choose or drop [campus.txt](samples/campus.txt) and inspect chunks. In Evaluation Datasets import [campus.json](samples/campus.json). Import persists immediately. Use the annotation editor to select source text, assign a grade and save a new snapshot. Upload revisions with distinct names. Existing dataset references prevent deletion.
3. For the challenge benchmark create a separate empty project. Upload [field-v1.txt](samples/field-v1.txt) and import [field-v1.json](samples/field-v1.json) plus [generation-v1.json](samples/generation-v1.json). Unique filenames resolve to project-specific UUIDs.
4. In RAG Playground choose documents and qwen2.5:3b for grounded extraction. Matched citations verify text presence. Inspect relevance separately. No tools are exposed to the model. If Ollama is unavailable the passages remain visible.
5. In Experiments select the 22-item dataset. Use sentence windows of 125 characters, overlap 12, K=3 and MiniLM. Start one run per retrieval method with generation off. Run the seven-question subset separately with hybrid retrieval and qwen2.5:3b. Inspect progress or open Reports for per-question details and downloads.
6. Compare accepts completed runs with identical corpus and dataset hashes. Review settings before interpreting quality and latency. See [metrics](docs/metrics.md), [coordinates](docs/documents.md) and [generation PDF](docs/nexus/generation.pdf).

## Local security and recovery

Express issues a signed eight-hour JWT inside a strict HttpOnly cookie. Production mode requires HTTPS for the Secure cookie. Local development uses loopback HTTP. Login rotates the single active session and logout revokes it. Writes require a configured browser Origin. Express verifies X-Project-Id against the signed-in account and supplies its own project and internal service headers to FastAPI. Public status probes carry no project data. Keep local ports and MongoDB off the public network. The application trusts the host and local database administrators.

Legacy resources remain untouched in base collections, inaccessible through the project API. There is no automatic migration. Import source and annotation files explicitly as above. The opt-in command `node backend/test/isolation.mjs` runs against live services and creates two synthetic accounts and projects. Use an isolated development instance.

Use one Python process. One worker accepts up to three outstanding jobs. First access to a project after restart marks unfinished jobs interrupted. Submit a fresh run to retry. Historical snapshots retain retrieved text. OCR and durable queueing are outside this milestone.

Dense search uses normalized CPU embeddings and Qdrant local in-memory cosine similarity. BM25 uses the BM25Plus implementation with delta zero for positive inverse document frequency on tiny corpora. Hybrid sums reciprocal ranks with constant 60. One index is cached by database, ordered document UUIDs and hashes, model and chunk settings. A cold start or configuration change rebuilds it. Token overflow raises an error. The corpus is capped at one million characters and 5000 chunks. The API schema is available at http://127.0.0.1:8101/docs for reference. Send writes through Express at http://127.0.0.1:8100/api/core.
