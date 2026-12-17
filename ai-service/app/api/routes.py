from fastapi import APIRouter, Request

from app.services.health import Health

router = APIRouter()


@router.get("/api/health")
def health(request: Request) -> Health:
    return Health(name=request.app.title, version=request.app.version)
