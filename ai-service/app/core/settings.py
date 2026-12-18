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
    llm_provider: str = "ollama"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    ollama_model: str = "qwen2.5:3b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_request_timeout: float = Field(default=45.0, ge=5.0, le=300.0)
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    groq_max_requests_per_run: int = Field(default=8, ge=1, le=50)
    groq_max_tokens_per_run: int = Field(default=16000, ge=500, le=100000)
    max_upload_bytes: int = Field(default=26214400, ge=1024, le=104857600)
    max_extracted_chars: int = Field(default=2000000, ge=1000, le=10000000)
    max_pdf_pages: int = Field(default=500, ge=1, le=2000)
    max_corpus_chars: int = Field(default=4000000, ge=1000, le=20000000)
    max_corpus_chunks: int = Field(default=10000, ge=100, le=50000)

    @field_validator("llm_provider")
    @classmethod
    def valid_llm_provider(cls, value: str) -> str:
        cleaned = (value or "ollama").strip().lower()
        if cleaned not in ("ollama", "groq"):
            raise ValueError("LLM_PROVIDER must be 'ollama' or 'groq'")
        return cleaned

    @field_validator("ollama_url", "groq_base_url")
    @classmethod
    def valid_ollama_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not re.match(r"^https?://[^/\s]+", cleaned):
            raise ValueError("Provider base URL must be a valid http(s) URL")
        return cleaned
