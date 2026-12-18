import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError
from starlette.exceptions import HTTPException

from app.api.core import router as core
from app.api.routes import router
from app.core.settings import Settings


def create_app() -> FastAPI:
    app = FastAPI(title="RAGEval AI", version="0.1.0")
    app.include_router(router)
    app.include_router(core)

    @app.middleware("http")
    async def local_gateway(request: Request, call_next):
        if request.url.path.startswith("/api/core") and request.method == "POST":
            if (
                request.headers.get("origin")
                or not request.headers.get("content-length", "").isdigit()
            ):
                return JSONResponse({"error": "Submit through Express"}, 403)
            if int(request.headers["content-length"]) > 5242880:
                return JSONResponse({"error": "Maximum request size is 5 MiB"}, 413)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        error = exc.errors()[0]
        return JSONResponse({"error": str(error["loc"][-1]) + ": " + error["msg"]}, 422)

    @app.exception_handler(ValueError)
    async def rejected(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, 400)

    @app.exception_handler(PyMongoError)
    async def storage(request: Request, exc: PyMongoError) -> JSONResponse:
        return JSONResponse({"error": "MongoDB unavailable or record too large"}, 503)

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
    config = Settings()
    uvicorn.run(create_app(), host=config.host, port=config.port)
