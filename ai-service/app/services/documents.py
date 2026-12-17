import re
from hashlib import sha256
from typing import Literal
from uuid import uuid4

import pymupdf
from pydantic import BaseModel, Field, model_validator


class Chunking(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence"] = "recursive"
    size: int = Field(320, ge=16, le=4096)
    overlap: int = Field(40, ge=0)

    @model_validator(mode="after")
    def valid(self):
        if self.overlap >= self.size:
            raise ValueError("Overlap must be smaller than size")
        return self


def extract(name: str, data: bytes) -> dict:
    name = re.split(r"[/\\]", name)[-1]
    if not re.fullmatch(r"[\w .()-]{1,120}\.(pdf|md|txt|markdown)", name, re.I):
        raise ValueError("Use a simple PDF, TXT or Markdown filename")
    if not 0 < len(data) <= 5 * 1024**2:
        raise ValueError("File must be nonempty and at most 5 MiB")
    try:
        if name.lower().endswith(".pdf"):
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if (
                    not pdf.is_pdf
                    or pdf.is_repaired
                    or pdf.needs_pass
                    or len(pdf) > 200
                ):
                    raise ValueError()
                pages = []
                length = 0
                for page in pdf:
                    pages.append(page.get_text())
                    length += len(pages[-1])
                    if length > 500000:
                        raise ValueError()
                text = "\n".join(pages)
        else:
            text = data.decode("utf-8-sig")
    except Exception as exc:
        raise ValueError("Invalid UTF-8 or unreadable PDF (maximum 200 pages)") from exc
    if (
        not text.strip()
        or re.search(r"[\x00-\x08\x0e-\x1f]", text)
        or len(text) > 500000
    ):
        raise ValueError(
            "Expected readable text up to 500000 characters. OCR unavailable"
        )
    return dict(
        _id=str(uuid4()),
        name=name,
        version=sha256(text.encode()).hexdigest(),
        text=text,
        characters=len(text),
        bytes=len(data),
    )


def split(doc: dict, c: Chunking) -> list[dict]:
    text = doc["text"]
    result = []
    start = 0
    windows = 0
    while start < len(text):
        windows += 1
        if windows > 5000:
            raise ValueError("Too many windows. Increase size or reduce overlap")
        end = min(len(text), start + c.size)
        if c.strategy != "fixed" and end < len(text):
            boundaries = [r"(?<=[.!?])\s+"]
            if c.strategy == "recursive":
                boundaries = [r"\n\n", r"\n", *boundaries, r"\s+"]
            for pattern in boundaries:
                cuts = [
                    m.end()
                    for m in re.finditer(pattern, text[start:end])
                    if m.end() > c.overlap
                ]
                if cuts:
                    end = start + cuts[-1]
                    break
        passage = text[start:end]
        if passage.strip():
            result.append(
                dict(
                    document=doc["_id"],
                    name=doc["name"],
                    start=start,
                    end=end,
                    text=passage,
                    words=len(passage.split()),
                )
            )
        if end == len(text):
            break
        start = end - c.overlap

    return result
