# RAGEval

Comparing retrieval-augmented generation systems requires repeatable measurements of retrieval and answer quality. RAGEval will support those comparisons. Phase 1 establishes service boundaries and makes outages visible before evaluation workloads are added.

## Architecture and files

- frontend/ contains the React and Tailwind status dashboard, Vite configuration, typed client, hook and jsdom tests. The browser calls Express only.
- backend/ contains the Express app and server, environment schema, routes, controllers, middleware, Mongoose and HTTP checks, and separate unit and integration tests. Express will coordinate evaluation and persist results in MongoDB.
- ai-service/ contains FastAPI routes, settings, health schema, app factory and tests. Python will host AI workloads later.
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
- [ ] GET http://127.0.0.1:8101/api/health returns 200 with status ok, name, version and models set to not_configured.
- [ ] GET http://127.0.0.1:8100/api/ready returns 200 with ready, mongodb and ai all true. Each request checks MongoDB and Python concurrently. An unavailable dependency yields 503 with ready false and the corresponding flag false.
- [ ] Confirm three connected rows in the [dashboard](docs/ready.png). Stop Python and click Recheck. Verify [only Python is unavailable](docs/outage.png) and Express still responds.
- [ ] Restart Python and click Recheck to confirm [recovery](docs/recovered.png).
- [ ] Stop Express and click Recheck. Dependency status should be unknown.

The dashboard checks on load and on demand. This local foundation has no authentication, document processing, embeddings, inference, experiment execution or evaluation. No models, Ollama, Redis or Qdrant are required.
