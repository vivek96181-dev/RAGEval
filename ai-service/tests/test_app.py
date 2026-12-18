import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.settings import Settings
from app.main import create_app


def test_health() -> None:
    response = TestClient(create_app()).get("/api/health")
    assert response.status_code == 200
    assert response.json() == dict(
        name="RAGEval AI", version="0.1.0", status="ok", models="on_demand"
    )


def test_metadata() -> None:
    assert create_app().openapi()["info"] == dict(title="RAGEval AI", version="0.1.0")


def test_invalid_port() -> None:
    with pytest.raises(ValidationError):
        Settings(port=65536)


def test_ollama_url_validation() -> None:
    assert Settings(ollama_url="http://host.docker.internal:11434/").ollama_url == (
        "http://host.docker.internal:11434"
    )
    with pytest.raises(ValidationError):
        Settings(ollama_url="ftp://localhost:11434")


def test_errors() -> None:
    app = create_app()

    @app.get("/exception")
    def fail() -> None:
        raise RuntimeError("secret")

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/missing").json() == {"error": "Not found"}
    response = client.get("/exception")
    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error"}
