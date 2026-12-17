from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")
    port: int = Field(default=8101, ge=1, le=65535)
    service_key: str = ""
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    database: str = "rageval_dev"
