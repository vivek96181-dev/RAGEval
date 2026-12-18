from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from uuid import uuid4

from app.services import llm as llm_mod
from app.services.datasets import digest
from app.services.llm import resolve_model
from app.services.metrics import aggregate, evaluate
from app.services.rag import run
from app.services.search import Config

_cancel_lock = Lock()
_cancelled: set[str] = set()


def request_cancel(experiment_id: str) -> None:
    with _cancel_lock:
        _cancelled.add(experiment_id)


def is_cancelled(experiment_id: str) -> bool:
    with _cancel_lock:
        return experiment_id in _cancelled


def clear_cancel(experiment_id: str) -> None:
    with _cancel_lock:
        _cancelled.discard(experiment_id)


def create_record(dataset: dict, docs: list[dict], config: Config) -> dict:
    corpus = [{"id": d["_id"], "version": d["version"]} for d in docs]
    if not corpus:
        raise ValueError("Empty corpus")
    eff_provider = (
        llm_mod.infer_provider(model=config.generation, explicit_provider=config.provider)
        if config.generation != "none"
        else "none"
    )
    eff_model = (
        resolve_model(eff_provider, config.generation)
        if config.generation != "none"
        else "none"
    )
    return dict(
        _id=str(uuid4()),
        methodology="Nexus v1 | 50% span overlap, one gain per hit. Macro means exclude missing scores. Abstention separate. Exact extractive evidence only. Synthetic results may not generalize.",
        created=datetime.now(timezone.utc).isoformat(),
        dataset=dataset["_id"],
        name=dataset["name"],
        dataset_version=dataset["version"],
        synthetic=bool(dataset.get("synthetic", False)),
        corpus=corpus,
        corpus_version=digest(corpus),
        config=config.model_dump(),
        provider=eff_provider,
        model=eff_model,
        status="queued",
        progress=0,
        total=len(dataset["items"]),
    )


def execute(db, record: dict, dataset: dict, docs: list[dict], config: Config):
    start = perf_counter()
    exp_id = record["_id"]
    query = {"_id": exp_id}

    def update(**fields):
        fields["duration_ms"] = round((perf_counter() - start) * 1000, 2)
        db.experiments.update_one(query, {"$set": fields})

    try:
        if is_cancelled(exp_id):
            update(status="cancelled", error="Cancelled by user")
            return
        update(status="running")
        rows = []
        for i, item in enumerate(dataset["items"], 1):
            if is_cancelled(exp_id):
                update(
                    status="cancelled",
                    error="Cancelled by user",
                    metrics=aggregate(rows) if rows else {},
                )
                return
            result = run(db.name, docs, item["question"], config)
            row = {**item, **result, **evaluate(result, item, config.k)}
            db.results.insert_one(dict(row, experiment=exp_id, number=i))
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
    finally:
        clear_cancel(exp_id)


def comparable(records: list[dict]) -> bool:
    return (
        all(r["status"] == "completed" for r in records)
        and len({(r["dataset_version"], r["corpus_version"]) for r in records}) == 1
    )
