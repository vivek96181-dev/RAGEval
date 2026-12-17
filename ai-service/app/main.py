import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.api.routes import router
from app.core.settings import Settings


def create_app() -> FastAPI:
    app = FastAPI(title="RAGEval AI", version="0.1.0")
    app.include_router(router)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            {"error": "Not found" if exc.status_code == 404 else "Request failed"},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"error": "Internal server error"}, status_code=500)

    return app


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=Settings().port)
