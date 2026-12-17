from typing import Literal

from pydantic import BaseModel


class Health(BaseModel):
    name: str
    version: str
    status: Literal["ok"] = "ok"
    models: Literal["not_configured"] = "not_configured"
