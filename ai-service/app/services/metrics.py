import re
from collections import Counter
from math import log2
from statistics import mean


def tokens(value: str) -> list[str]:
    return re.findall(r"\w+", value.casefold())


def answer_scores(answer: str, expected: str) -> dict:
    a, b = tokens(answer), tokens(expected)
    common = sum((Counter(a) & Counter(b)).values())
    return dict(exact=int(a == b), f1=2 * common / (len(a) + len(b)) if a or b else 0)


def dcg(grades: list[int]) -> float:
    return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(grades))


def retrieval_scores(hits: list[dict], spans: list[dict], k: int) -> dict:
    remaining = {
        (s["document"], s["start"], s["end"]): s.get("grade", 1) for s in spans
    }
    ideal = dcg(sorted(remaining.values(), reverse=True)[:k])
    count = len(remaining)
    gains = []
    seen = set()
    for h in hits[:k]:
        identity = (h["document"], h["start"], h["end"])
        matches = [
            key
            for key in remaining
            if key[0] == h["document"]
            and 2 * (min(h["end"], key[2]) - max(h["start"], key[1])) >= key[2] - key[1]
        ]
        if matches and identity not in seen:
            gains.append(remaining.pop(max(matches, key=remaining.get)))
        else:
            gains.append(0)
        seen.add(identity)
    found = sum(g > 0 for g in gains)
    return dict(
        precision=found / k,
        recall=found / count if count else 0,
        mrr=next((1 / i for i, g in enumerate(gains, 1) if g), 0),
        ndcg=dcg(gains) / ideal if ideal else 0,
    )


def evaluate(result: dict, item: dict, k: int) -> dict:
    if item.get("unanswerable"):
        status = result.get("validation")
        return {
            "abstention": int(status == "abstained")
            if status in ("abstained", "verified", "rejected")
            else None
        }
    scores = retrieval_scores(result["hits"], item["spans"], k)
    if result["answer"] is not None and result.get("validation") != "unavailable":
        scores.update(answer_scores(result["answer"], item["expected"]))
    return scores


def aggregate(rows: list[dict]) -> dict:
    fields = [
        "abstention",
        "precision",
        "recall",
        "mrr",
        "ndcg",
        "exact",
        "f1",
        "retrieval_ms",
        "generation_ms",
        "total_ms",
        "index_ms",
    ]
    result = {}
    for key in fields:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = mean(values) if values else None
    return result
