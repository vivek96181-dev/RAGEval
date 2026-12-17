import json
from pathlib import Path

import pytest

from app.services.datasets import Dataset, validate
from app.services.documents import extract


def test_sample():
    root = Path(__file__).resolve().parents[2] / "samples"
    doc = extract("campus.txt", (root / "campus.txt").read_bytes())
    dataset = Dataset(**json.loads((root / "campus.json").read_text()))
    with pytest.raises(ValueError):
        validate(dataset, [])
    validate(dataset, [doc])
    for item in dataset.items:
        span = item.spans[0]
        assert item.expected in doc["text"][span.start : span.end]
    span.end = 999999
    with pytest.raises(ValueError):
        validate(dataset, [doc])
