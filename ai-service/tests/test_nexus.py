import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api.core import recover
from app.main import create_app
from app.services.datasets import Dataset, validate
from app.services.documents import extract
from app.services.metrics import aggregate, evaluate
from app.services.rag import assemble, grounded
from app.services.reports import safe


def test_internal():
    client = TestClient(create_app())
    assert client.get("/api/core/documents").status_code == 401
    assert (
        client.get(
            "/api/core/experiments", headers={"x-service-key": "fake"}
        ).status_code
        == 401
    )


def test_recovery():
    db = MagicMock()
    recover(db)
    recover(db)
    db.experiments.update_many.assert_called_once()
    assert (
        db.experiments.update_many.call_args.args[1]["$set"]["status"] == "interrupted"
    )


root = Path(__file__).resolve().parents[2]


def test_orion():
    row = json.loads((root / "docs/generation.json").read_text())["rows"][0]
    passages = assemble(row["hits"])
    assert len(passages) == 3
    assert grounded({}, passages)["citation"] is None
    assert (
        grounded({"answer": "8 AM on weekdays", "source": 1}, passages)["citation"] == 1
    )
    assert grounded({"answer": "9 AM", "source": 1}, passages)["citation"] is None


@pytest.mark.parametrize(
    "status,expected",
    [("abstained", 1), ("verified", 0), ("rejected", 0), ("unavailable", None)],
)
def test_abstention(status, expected):
    score = evaluate({"validation": status}, {"unanswerable": True}, 3)
    assert score == {"abstention": expected}
    assert aggregate([score])["recall"] is None


def test_field():
    doc = extract("field-v1.txt", (root / "samples/field-v1.txt").read_bytes())
    data = Dataset.model_validate_json((root / "samples/field-v1.json").read_bytes())
    assert len(validate(data, [doc])["items"]) == 22
    data.items[0].spans = []
    with pytest.raises(ValueError):
        validate(data, [doc])


def test_csv():
    assert safe("  =1+1") == "'  =1+1"
    assert safe("\tcmd") == "'\tcmd"
    assert safe("\rcmd") == "'\rcmd"


def test_export_snapshot():
    import csv
    import io

    import pymupdf

    from app.services.reports import csv_report, pdf_report

    record = json.loads((root / "docs/nexus/generation.json").read_bytes())
    record["rows"][0]["question"] = "=1+1 <b>unsafe</b>"
    exported = list(csv.DictReader(io.StringIO(csv_report(record))))
    assert exported[0]["question"].startswith("'=")
    with pymupdf.open(stream=pdf_report(record), filetype="pdf") as doc:
        text = " ".join(p.get_text() for p in doc)
        assert "<b>unsafe</b>" in text and record["corpus_version"] in text


def test_no_model_keeps_retrieval(monkeypatch):
    from app.services import rag
    from app.services.search import Config

    hit = {"text": "Orion opens at 8 AM"}
    monkeypatch.setattr(rag, "retrieve", lambda *args: {"hits": [hit]})

    def offline(*args):
        raise ValueError("Unavailable")

    monkeypatch.setattr(rag, "chat", offline)
    result = rag.run("test", [], "When?", Config(generation="qwen2.5:3b"))
    assert result["hits"] == [hit] and result["validation"] == "unavailable"
    assert result["answer"] is None and result["generation_ms"] is None
