import re
from threading import RLock
from time import perf_counter
from typing import Literal

from pydantic import Field
from rank_bm25 import BM25Plus

from app.services.documents import Chunking, split


class Config(Chunking):
    embedding: Literal[
        "sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"
    ] = "sentence-transformers/all-MiniLM-L6-v2"
    method: Literal["dense", "bm25", "hybrid"] = "dense"
    k: int = Field(3, ge=1, le=10)
    generation: Literal["none", "qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b"] = "none"


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def elapsed(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


class Encoder:
    model = None
    name = ""

    def load(self, name: str):
        if self.name != name:
            self.model = None
            self.name = ""
            try:
                import torch
                from sentence_transformers import SentenceTransformer

                torch.set_num_threads(4)
                self.model = SentenceTransformer(
                    name, device="cpu", local_files_only=True
                )
                self.name = name
            except Exception as exc:
                raise ValueError(
                    "Embedding model unavailable. Install "
                    + name
                    + " in the local cache"
                ) from exc
        return self.model

    def lengths(self, texts: list[str]) -> list[int]:
        counts = [
            len(ids)
            for ids in self.model.tokenizer(texts, truncation=False)["input_ids"]
        ]
        if max(counts) > self.model.max_seq_length:
            raise ValueError(
                f"Input has {max(counts)} tokens, model limit {self.model.max_seq_length}. Reduce chunk size or query length"
            )
        return counts

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=16
        )


encoder = Encoder()
lock = RLock()


# Single process, one corpus index at a time. Switching rankers reuses vectors.
class Index:
    def __init__(self, docs: list[dict], c: Config):
        self.chunks = []
        for doc in docs:
            self.chunks.extend(split(doc, c))
            if len(self.chunks) > 5000:
                raise ValueError("Maximum 5000 chunks per corpus")
        if not self.chunks:
            raise ValueError("Upload a document first")
        words = [terms(row["text"]) for row in self.chunks]
        if not any(words):
            raise ValueError("No searchable words")
        self.bm25 = BM25Plus(words, delta=0)
        self.vectors = None

    def prepare(self, c: Config):
        if self.vectors is not None:
            return
        from qdrant_client import QdrantClient, models

        encoder.load(c.embedding)
        texts = [row["text"] for row in self.chunks]
        for row, count in zip(self.chunks, encoder.lengths(texts)):
            row["tokens"] = count
        vectors = encoder.encode(texts)
        store = QdrantClient(":memory:")
        store.create_collection(
            "chunks",
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        store.upload_collection("chunks", vectors=vectors, ids=list(range(len(texts))))
        self.vectors = store

    def rank(self, q: str, c: Config) -> list[dict]:
        ranks = []
        if c.method != "dense":
            scores = self.bm25.get_scores(terms(q))
            ranks.append(
                [
                    (i, float(scores[i]))
                    for i in scores.argsort(kind="stable")[::-1]
                    if scores[i] > 0
                ]
            )
        if c.method != "bm25":
            query = (
                "Represent this sentence for searching relevant passages: "
                if c.embedding.startswith("BAAI")
                else ""
            ) + q
            encoder.lengths([query])
            hits = self.vectors.query_points(
                "chunks",
                query=encoder.encode([query])[0].tolist(),
                limit=len(self.chunks),
            ).points
            ranks.append([(point.id, point.score) for point in hits])
        ranking = fuse(ranks) if len(ranks) > 1 else ranks[0]
        return [dict(self.chunks[i], score=score) for i, score in ranking[: c.k]]


def fuse(ranks: list) -> list:
    scores = {}
    for ranking in ranks:
        for position, (i, _) in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (60 + position)
    return sorted(scores.items(), key=lambda pair: -pair[1])


cached_key = None
cached = None


def retrieve(project: str, docs: list[dict], q: str, c: Config) -> dict:
    global cached_key, cached
    with lock:
        start = perf_counter()
        key = (
            project,
            tuple((d["_id"], d["version"]) for d in docs),
            c.strategy,
            c.size,
            c.overlap,
            c.embedding,
        )
        if key != cached_key:
            cached = Index(docs, c)
            cached_key = key
        if c.method != "bm25":
            encoder.load(c.embedding)
            cached.prepare(c)
        indexing = elapsed(start)
        start = perf_counter()
        hits = cached.rank(q, c)
        return dict(
            hits=hits,
            index_ms=indexing,
            retrieval_ms=elapsed(start),
            chunks=len(cached.chunks),
        )
