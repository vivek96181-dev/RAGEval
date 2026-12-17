from app.services.documents import extract
from app.services.search import Config, fuse, retrieve


def test_rrf():
    assert fuse([[(1, 3), (2, 1)], [(2, 4)]])[0] == (2, 1 / 62 + 1 / 61)


def test_keyword():
    docs = [
        extract("a.txt", x.encode()) for x in ["fox runs", "cat sleeps", "dogs bark"]
    ]
    assert (
        retrieve("test", docs, "fox", Config(method="bm25"))["hits"][0]["text"]
        == "fox runs"
    )
