import re

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    host: str = "127.0.0.1"
    port: int = Field(default=8101, ge=1, le=65535)
    service_key: str = ""
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    database: str = "rageval_dev"
    ollama_url: str = "http://127.0.0.1:11434"

    @field_validator("ollama_url")
    @classmethod
    def valid_ollama_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not re.match(r"^https?://[^/\s]+", cleaned):
            raise ValueError("OLLAMA_URL must be a valid http(s) URL")
        return cleaned
