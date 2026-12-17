import json
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field


class Span(BaseModel):
    document: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    grade: int = Field(default=1, ge=1, le=5)


class Example(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    expected: str = Field(min_length=1, max_length=2000)
    spans: list[Span] = Field(max_length=50)
    unanswerable: bool = False


class Dataset(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    items: list[Example] = Field(min_length=1, max_length=100)


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate(data: Dataset, docs: list[dict]) -> dict:
    sources = {doc["_id"]: doc for doc in docs}
    for item in data.items:
        if item.unanswerable == bool(item.spans):
            raise ValueError(
                "Answerable questions need spans and unanswerable questions must have none"
            )
        seen = set()
        for span in item.spans:
            if span.document not in sources:
                matches = [d for d in docs if d["name"] == span.document]
                if len(matches) != 1:
                    raise ValueError(
                        "Unknown or ambiguous source: " + span.document[:120]
                    )
                span.document = matches[0]["_id"]
            text = sources[span.document]["text"]
            key = (span.document, span.start, span.end)
            if (
                key in seen
                or span.end > len(text)
                or not text[span.start : span.end].strip()
            ):
                raise ValueError("Duplicate, empty or out-of-range source span")
            seen.add(key)
    record = data.model_dump()
    record["version"] = digest(record["items"])
    return record
