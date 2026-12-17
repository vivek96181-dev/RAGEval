from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from app.services.datasets import digest
from app.services.metrics import aggregate, evaluate
from app.services.rag import run
from app.services.search import Config


def create_record(dataset: dict, docs: list[dict], config: Config) -> dict:
    corpus = [{"id": d["_id"], "version": d["version"]} for d in docs]
    if not corpus:
        raise ValueError("Empty corpus")
    return dict(
        _id=str(uuid4()),
        methodology="Nexus v1 | 50% span overlap, one gain per hit. Macro means exclude missing scores. Abstention separate. Exact extractive evidence only. Synthetic results may not generalize.",
        created=datetime.now(timezone.utc).isoformat(),
        dataset=dataset["_id"],
        name=dataset["name"],
        dataset_version=dataset["version"],
        corpus=corpus,
        corpus_version=digest(corpus),
        config=config.model_dump(),
        status="queued",
        progress=0,
        total=len(dataset["items"]),
    )


def execute(db, record: dict, dataset: dict, docs: list[dict], config: Config):
    start = perf_counter()
    query = {"_id": record["_id"]}

    def update(**fields):
        fields["duration_ms"] = round((perf_counter() - start) * 1000, 2)
        db.experiments.update_one(query, {"$set": fields})

    try:
        update(status="running")
        rows = []
        for i, item in enumerate(dataset["items"], 1):
            result = run(db.name, docs, item["question"], config)
            row = {**item, **result, **evaluate(result, item, config.k)}
            db.results.insert_one(dict(row, experiment=record["_id"], number=i))
            rows.append(row)
            update(progress=i)
        update(status="completed", metrics=aggregate(rows))
    except Exception as exc:
        update(
            status="failed",
            error=str(exc)
            if isinstance(exc, ValueError)
            else "Experiment execution failed",
        )


def comparable(records: list[dict]) -> bool:
    return (
        all(r["status"] == "completed" for r in records)
        and len({(r["dataset_version"], r["corpus_version"]) for r in records}) == 1
    )
