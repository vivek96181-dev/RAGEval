import pymupdf
import pytest

from app.services.documents import Chunking, extract, split


@pytest.mark.parametrize("strategy", ["fixed", "sentence", "recursive"])
def test_split(strategy):
    doc = extract("../test.md", b"First sentence. Second sentence. Third sentence.")
    assert doc["name"] == "test.md"
    chunks = split(doc, Chunking(strategy=strategy, size=24, overlap=4))
    assert len(chunks) > 1 and chunks[-1]["end"] == len(doc["text"])
    for chunk in chunks:
        assert chunk["text"] == doc["text"][chunk["start"] : chunk["end"]]


def test_pdf():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Example")
        assert "Example" in extract("file.pdf", pdf.tobytes())["text"]


@pytest.mark.parametrize(
    "name,data",
    [
        ("x.txt", b""),
        ("x.pdf", b"bad"),
        ("x.exe", b"abc"),
        ("x.md", b"  "),
        ("x.txt", b"x" * 5242881),
    ],
)
def test_reject(name, data):
    with pytest.raises(ValueError):
        extract(name, data)
