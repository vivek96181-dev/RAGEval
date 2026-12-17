from app.services.rag import INSUFFICIENT, assemble, grounded


def test_evidence():
    passages = assemble([{"text": "x" * 3000}, {"text": "A red bus"}])
    assert grounded({"answer": "red", "source": 2}, passages)["citation"] == 2
    assert grounded({"answer": "blue", "source": 2}, passages)["answer"] == INSUFFICIENT
    assert grounded({"answer": "red", "source": 1}, passages)["citation"] is None
