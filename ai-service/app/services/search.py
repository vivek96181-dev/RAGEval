import re
from collections import OrderedDict
from threading import RLock
from time import perf_counter
from typing import Literal

from pydantic import Field
from rank_bm25 import BM25Plus

from app.core.settings import Settings
from app.services.documents import (
    Chunking,
    page_for_offset,
    paragraph_for_offset,
    split,
)


class Config(Chunking):
    embedding: Literal[
        "sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"
    ] = "sentence-transformers/all-MiniLM-L6-v2"
    method: Literal["dense", "bm25", "hybrid"] = "dense"
    k: int = Field(5, ge=1, le=15)
    provider: Literal["ollama", "groq"] | None = None
    cloud_consent: bool = False
    generation: Literal[
        "none",
        "qwen2.5:3b",
        "qwen3:4b",
        "qwen2.5:1.5b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ] = "none"


def _is_heading_line(line: str) -> str | None:
    cleaned = re.sub(r"^#+\s*", "", line).strip()
    if not cleaned or cleaned.startswith("[Page "):
        return None
    if (
        4 <= len(cleaned) <= 85
        and len(cleaned.split()) <= 10
        and not cleaned.endswith((".", "?", "!"))
        and (
            line.lstrip().startswith("#")
            or cleaned.isupper()
            or cleaned.istitle()
            or bool(re.match(r"^\d+(?:\.\d+)*\s+\S+", cleaned))
        )
    ):
        return cleaned
    return None


def extract_heading(doc: dict | None, start: int) -> str | None:
    """Find the closest section heading within or preceding chunk start."""
    if not doc:
        return None
    text = doc.get("text", "")
    # First check lines starting at or near the chunk itself (e.g., chunk #0 beginning with a heading)
    for line in text[max(0, start) : start + 160].splitlines()[:3]:
        found = _is_heading_line(line)
        if found:
            return found
    if start <= 0:
        return None
    window = text[max(0, start - 500) : start]
    for line in reversed(window.splitlines()):
        found = _is_heading_line(line)
        if found:
            return found
    return None


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def elapsed(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


class Encoder:
    model = None
    name = ""

    def load(self, name: str) -> tuple[object, bool]:
        """Load SentenceTransformer on CPU if not cached; return (model, cold_load)."""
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
                return self.model, True
            except Exception as exc:
                raise ValueError(
                    "Embedding model unavailable. Install "
                    + name
                    + " in the local cache"
                ) from exc
        return self.model, False

    def lengths(self, texts: list[str]) -> list[int]:
        counts = [
            len(ids)
            for ids in self.model.tokenizer(texts, truncation=False)["input_ids"]
        ]
        if counts and max(counts) > self.model.max_seq_length:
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


class Index:
    def __init__(self, docs: list[dict], c: Config):
        max_chunks = Settings().max_corpus_chunks
        self.docs_by_id = {d["_id"]: d for d in docs}
        self.chunks = []
        for doc in docs:
            self.chunks.extend(split(doc, c))
            if len(self.chunks) > max_chunks:
                raise ValueError(f"Maximum {max_chunks} chunks per corpus")
        if not self.chunks:
            raise ValueError("Upload a document first")
        words = [terms(row["text"]) for row in self.chunks]
        if not any(words):
            raise ValueError("No searchable words")
        self.bm25 = BM25Plus(words, delta=0)
        self.vectors = None

    def _split_oversized_adaptive(self, max_tokens: int) -> None:
        """Split adaptive chunks exceeding tokenizer budget instead of truncating."""
        updated = []
        changed = False
        for row in self.chunks:
            count = len(
                encoder.model.tokenizer([row["text"]], truncation=False)["input_ids"][0]
            )
            if count <= max_tokens or len(row["text"]) <= 32:
                updated.append(row)
                continue
            changed = True
            doc = self.docs_by_id.get(row["document"], {"_id": row["document"], "name": row["name"], "text": row["text"]})
            text = row["text"]
            mid = len(text) // 2
            ws = text.rfind(" ", 16, mid + 32)
            cut = ws if ws > 16 else mid
            for s_off, e_off in [(0, cut), (max(0, cut - 20), len(text))]:
                abs_s = row["start"] + s_off
                abs_e = row["start"] + e_off
                part = text[s_off:e_off]
                if part.strip():
                    p_start, p_end = page_for_offset(doc, abs_s, abs_e)
                    updated.append(
                        dict(
                            document=row["document"],
                            name=row["name"],
                            start=abs_s,
                            end=abs_e,
                            page=p_start,
                            page_end=p_end,
                            text=part,
                            words=len(part.split()),
                        )
                    )
        if changed:
            self.chunks = updated
            self.bm25 = BM25Plus([terms(r["text"]) for r in self.chunks], delta=0)

    def prepare(self, c: Config) -> bool:
        """Ensure dense vectors are indexed in Qdrant; return True if built now."""
        if self.vectors is not None:
            return False
        from qdrant_client import QdrantClient, models

        _, cold_model = encoder.load(c.embedding)
        if c.strategy == "adaptive":
            self._split_oversized_adaptive(encoder.model.max_seq_length)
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
        return True or cold_model

    def rank(self, q: str, c: Config, k_override: int | None = None) -> list[dict]:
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
        limit = k_override if k_override is not None else c.k
        results = []
        for i, score in ranking[:limit]:
            row = dict(self.chunks[int(i)], score=float(score), chunk_index=int(i))
            doc = self.docs_by_id.get(row["document"])
            if doc:
                row["paragraph"] = paragraph_for_offset(doc, row["start"], row["end"])
                heading = extract_heading(doc, row["start"])
                if heading:
                    row["heading"] = heading
            results.append(row)
        return results


def fuse(ranks: list) -> list:
    scores = {}
    for ranking in ranks:
        for position, (i, _) in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (60 + position)
    return sorted(scores.items(), key=lambda pair: -pair[1])


_index_cache: OrderedDict[tuple, Index] = OrderedDict()
MAX_CACHED_INDEXES = 4


def clear_cache() -> None:
    with lock:
        _index_cache.clear()


def get_or_build_index(
    project: str, docs: list[dict], c: Config
) -> tuple[Index, float, bool]:
    """Return (index, index_ms, cold_start) reusing cached BM25/Qdrant indexes."""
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
        cold_start = False
        idx = _index_cache.get(key)
        if idx is None:
            cold_start = True
            idx = Index(docs, c)
            _index_cache[key] = idx
            while len(_index_cache) > MAX_CACHED_INDEXES:
                _index_cache.popitem(last=False)
        else:
            _index_cache.move_to_end(key)

        if c.method != "bm25":
            _, cold_model = encoder.load(c.embedding)
            built_vectors = idx.prepare(c)
            cold_start = cold_start or cold_model or built_vectors
        return idx, elapsed(start), cold_start


def retrieve(
    project: str,
    docs: list[dict],
    q: str,
    c: Config,
    k_override: int | None = None,
) -> dict:
    with lock:
        idx, indexing, cold_start = get_or_build_index(project, docs, c)
        start = perf_counter()
        hits = idx.rank(q, c, k_override=k_override)
        return dict(
            hits=hits,
            index_ms=indexing,
            retrieval_ms=elapsed(start),
            chunks=len(idx.chunks),
            cold_start=cold_start,
        )
