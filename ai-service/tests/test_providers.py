import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import core as core_api
from app.main import create_app
from app.services import auto_eval, llm
from app.services import router as router_svc
from app.services.documents import extract
from app.services.rag import assemble
from app.services.search import Config, Index


def _fake_httpx_response(status_code: int, body: dict, headers: dict | None = None):
    return httpx.Response(
        status_code=status_code,
        headers=headers or {},
        content=json.dumps(body).encode("utf-8"),
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )


def test_groq_provider_success_and_usage(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_never_expose")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, trust_env=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _fake_httpx_response(
            200,
            {
                "choices": [
                    {"message": {"content": '{"answer": "8 AM", "source": 1}'}}
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 25,
                    "total_tokens": 145,
                },
            },
            headers={"x-ratelimit-remaining-requests": "29"},
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    with llm.provider_context(
        provider="groq", cloud_consent=True, model="openai/gpt-oss-120b"
    ) as tracker:
        out = llm.chat_completion(
            "openai/gpt-oss-120b",
            "Extract answer",
            {"question": "When?", "passages": [{"id": 1, "text": "Opens 8 AM."}]},
        )

    assert out == {"answer": "8 AM", "source": 1}
    assert captured["json"]["model"] == "openai/gpt-oss-120b"
    assert captured["json"]["response_format"] == {"type": "json_object"}
    assert captured["json"]["reasoning_effort"] == "low"
    assert "max_completion_tokens" in captured["json"]
    summary = tracker.summary()
    assert summary["requests"] == 1
    assert summary["total_tokens"] == 145
    assert summary["rate_limit"]["remaining_requests"] == "29"
    assert "gsk_test_key" not in json.dumps(summary)


def test_groq_consent_and_missing_key(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_never_expose")

    def boom(*args, **kwargs):
        raise AssertionError("HTTP call must not fire without consent or key")

    monkeypatch.setattr(llm.httpx, "post", boom)

    with pytest.raises(llm.LLMError) as exc_consent:
        with llm.provider_context(provider="groq", cloud_consent=False):
            llm.chat_completion("openai/gpt-oss-120b", "sys", {"q": "x"})
    assert exc_consent.value.code == "consent_required"

    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(llm.LLMError) as exc_key:
        with llm.provider_context(provider="groq", cloud_consent=True):
            llm.chat_completion("openai/gpt-oss-120b", "sys", {"q": "x"})
    assert exc_key.value.code == "missing_key"


def test_groq_rate_limit_and_no_silent_fallback(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_never_expose")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    monkeypatch.setattr(llm, "sleep", lambda _: None)

    calls = []

    def fake_post(url, headers=None, json=None, timeout=None, trust_env=None):
        calls.append(url)
        assert "11434" not in url, "Must never silently fall back to Ollama on Groq 429"
        return _fake_httpx_response(
            429,
            {"error": {"message": "Rate limit exceeded"}},
            headers={"retry-after": "2", "x-ratelimit-remaining-requests": "0"},
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    with pytest.raises(llm.LLMError) as exc_quota:
        with llm.provider_context(provider="groq", cloud_consent=True):
            llm.chat_completion("openai/gpt-oss-120b", "sys", {"q": "x"})

    assert exc_quota.value.code == "quota_exhausted"
    assert exc_quota.value.quota_exhausted is True
    assert exc_quota.value.retry_after == 2.0
    assert len(calls) == 2  # 1 initial + 1 bounded retry


def test_groq_timeout_bounded_retries(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_never_expose")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    monkeypatch.setattr(llm, "sleep", lambda _: None)

    attempts = 0

    def fake_timeout(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(llm.httpx, "post", fake_timeout)

    with pytest.raises(llm.LLMError) as exc:
        with llm.provider_context(provider="groq", cloud_consent=True):
            llm.chat_completion("openai/gpt-oss-120b", "sys", {"q": "x"})

    assert exc.value.code == "timeout"
    assert attempts == 2


def test_groq_budget_exhaustion(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_never_expose")
    monkeypatch.setenv("GROQ_MAX_REQUESTS_PER_RUN", "1")

    def fake_post(*args, **kwargs):
        return _fake_httpx_response(
            200,
            {
                "choices": [{"message": {"content": '{"answer": "ok"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    with llm.provider_context(provider="groq", cloud_consent=True):
        llm.chat_completion("openai/gpt-oss-120b", "sys", {"q": "1"})
        with pytest.raises(llm.LLMError) as exc:
            llm.chat_completion("openai/gpt-oss-120b", "sys", {"q": "2"})
    assert exc.value.code == "budget_exceeded"
    assert exc.value.quota_exhausted is True


def test_provider_status_hides_secrets(monkeypatch) -> None:
    secret = "gsk_super_secret_sentinel_value_999"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    svc_key = "unit-service-key-" + ("x" * 40)
    monkeypatch.setenv("SERVICE_KEY", svc_key)
    llm.clear_status_cache()

    monkeypatch.setattr(
        llm.httpx,
        "get",
        lambda *a, **kw: httpx.Response(
            200,
            content=json.dumps({"models": [{"name": "qwen2.5:3b"}]}).encode(),
            request=httpx.Request("GET", "http://127.0.0.1:11434/api/tags"),
        ),
    )

    monkeypatch.setattr(
        core_api, "client", {"rageval_test_p_11111111111141118111111111111111": None}
    )
    monkeypatch.setattr(core_api, "recover", lambda db: None)
    monkeypatch.setattr(
        core_api, "settings", SimpleNamespace(service_key=svc_key, database="rageval_test")
    )

    client = TestClient(create_app())
    res = client.get(
        "/api/core/providers",
        headers={
            "X-Service-Key": svc_key,
            "X-Project-Id": "11111111-1111-4111-8111-111111111111",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["providers"]["groq"]["configured"] is True
    assert body["providers"]["ollama"]["available"] is True
    assert secret not in res.text


def test_batched_judge_and_partial_failure(monkeypatch) -> None:
    doc = extract(
        "guide.txt",
        (
            "Solar Annex\n\n"
            "The lunar archive is in room 402 of North Hall. "
            "Orion observatory opens at 8 AM on weekdays."
        ).encode(),
    )
    cfg = Config(strategy="adaptive", size=380, overlap=60, k=3, generation="qwen2.5:3b")

    judge_calls = 0

    def fake_ref_chat(model, system, payload, num_predict=180):
        nonlocal judge_calls
        if "assessments" in system:
            judge_calls += 1
            return {
                "assessments": {
                    "dense": {
                        "claim_support": 1.0,
                        "answer_relevance": 1.0,
                        "answer_completeness": 1.0,
                        "unsupported_claims": [],
                        "missing_info": [],
                        "explanation": "Batch judged dense.",
                    },
                    "bm25": {
                        "claim_support": 1.0,
                        "answer_relevance": 1.0,
                        "answer_completeness": 1.0,
                        "unsupported_claims": [],
                        "missing_info": [],
                        "explanation": "Batch judged bm25.",
                    },
                    "hybrid": {
                        "claim_support": 1.0,
                        "answer_relevance": 1.0,
                        "answer_completeness": 1.0,
                        "unsupported_claims": [],
                        "missing_info": [],
                        "explanation": "Batch judged hybrid.",
                    },
                }
            }
        return {
            "status": "sufficient",
            "answer": "room 402 of North Hall",
            "relevant_ids": [1],
            "note": "Directly stated.",
        }

    cand_calls = 0

    def fake_cand_chat(model, system, payload, num_predict=180):
        nonlocal cand_calls
        cand_calls += 1
        return {"answer": "room 402 of North Hall", "source": 1}

    monkeypatch.setattr(auto_eval, "chat", fake_ref_chat)
    monkeypatch.setattr(router_svc, "chat", fake_cand_chat)

    res = auto_eval.auto_evaluate(
        "test-batch-proj", [doc], "Which room houses the lunar archive?", cfg
    )
    assert judge_calls == 1  # Batched 3 candidates into 1 call!
    assert len(res["candidates"]) == 3
    assert all(c["assessment"]["claim_support"] == 1.0 for c in res["candidates"])

    # Now simulate mid-run quota failure on candidate 2
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    groq_cfg = Config(
        strategy="adaptive",
        size=380,
        overlap=60,
        k=3,
        provider="groq",
        cloud_consent=True,
        generation="openai/gpt-oss-120b",
    )
    seq = 0

    def fake_partial(model, system, payload, num_predict=180):
        nonlocal seq
        seq += 1
        if seq == 2:
            raise llm.LLMError(
                "Groq quota exhausted",
                code="quota_exhausted",
                provider="groq",
                quota_exhausted=True,
            )
        return {"answer": "room 402 of North Hall", "source": 1}

    monkeypatch.setattr(router_svc, "chat", fake_partial)
    partial = auto_eval.auto_evaluate(
        "test-batch-proj", [doc], "Which room houses the lunar archive?", groq_cfg
    )
    assert partial["quota_exhausted"] is True
    assert partial["partial_failure"] is True
    assert partial["candidates"][0]["result"]["validation"] == "verified"
    assert partial["candidates"][1]["result"]["validation"] == "unavailable"
    assert partial["candidates"][2]["result"]["quota_exhausted"] is True


def test_context_assembly_headings_neighbors_dedup() -> None:
    doc = extract(
        "policy.md",
        (
            "# Solar Operations\n\n"
            "First paragraph explains reactor inspection intervals every thirty days. "
            "Second sentence adds calibration details for thermal sensors.\n\n"
            "Third paragraph states backup generators are tested monthly at noon.\n\n"
            "Unrelated appendix lists cafeteria menus on Friday."
        ).encode(),
    )
    cfg = Config(strategy="fixed", size=90, overlap=0, method="bm25", k=2, generation="none")
    idx = Index([doc], cfg)
    hits = idx.rank("reactor inspection intervals", cfg)
    assert hits[0].get("heading") == "Solar Operations"

    enriched = router_svc._enrich_context_hits(
        idx, hits, "reactor inspection intervals", max_total=6
    )
    assert len(enriched) >= 2
    assert any(h.get("neighbor") for h in enriched)

    # Deduplication preserves 1-based IDs matching hit positions
    dup_hits = [
        {"document": "d", "text": "Repeated policy line with over forty characters of text.", "page": 1},
        {"document": "d", "text": "Repeated policy line with over forty characters of text.", "page": 1},
        {"document": "d", "text": "Distinct second line with backup details.", "page": 2, "heading": "Ops"},
    ]
    assembled = assemble(dup_hits, max_bytes=2000)
    assert [p["id"] for p in assembled] == [1, 3]
    assert assembled[1]["heading"] == "Ops"


class _FakeCollection:
    def __init__(self) -> None:
        self.docs: list[dict] = []

    def insert_one(self, doc: dict) -> None:
        self.docs.append(dict(doc))

    def find(self, query=None, proj=None):
        rows = list(self.docs)
        if proj:
            rows = [{k: v for k, v in r.items() if k not in proj} for r in rows]

        class _Cursor(list):
            def sort(self, field, direction):
                return _Cursor(
                    sorted(self, key=lambda r: r.get(field, ""), reverse=direction < 0)
                )

            def limit(self, n):
                return list(self)[:n]

        return _Cursor(rows)

    def find_one(self, query: dict, proj=None):
        for r in self.docs:
            if query.get("cache_key") and r.get("cache_key") == query["cache_key"]:
                res = dict(r)
                if proj:
                    for k in proj:
                        res.pop(k, None)
                return res
        return None

    def delete_one(self, query: dict):
        before = len(self.docs)
        self.docs = [r for r in self.docs if r.get("_id") != query.get("_id")]
        return SimpleNamespace(deleted_count=before - len(self.docs))


class _FakeProjectDB:
    def __init__(self, name: str, docs: list[dict]) -> None:
        self.name = name
        self._docs = docs
        self.auto_evaluations = _FakeCollection()
        self.experiments = SimpleNamespace(update_many=lambda *a, **kw: None)

    def __getitem__(self, item):
        raise KeyError(item)


def test_auto_eval_cache_persistence_and_project_isolation(monkeypatch) -> None:
    doc = extract("doc.txt", b"Orion observatory opens at 8 AM on weekdays.")
    db_a = _FakeProjectDB("proj_a", [doc])
    db_b = _FakeProjectDB("proj_b", [])
    dbs = {
        "rageval_test_p_11111111111141118111111111111111": db_a,
        "rageval_test_p_22222222222242228222222222222222": db_b,
    }
    svc_key = "unit-service-key-" + ("x" * 40)

    monkeypatch.setattr(core_api, "client", dbs)
    monkeypatch.setattr(core_api, "recover", lambda db: None)
    monkeypatch.setattr(
        core_api, "settings", SimpleNamespace(service_key=svc_key, database="rageval_test")
    )
    monkeypatch.setattr(core_api, "_select_docs", lambda db, ids: db._docs)

    calls = 0

    def fake_auto_eval(project, docs, question, cfg):
        nonlocal calls
        calls += 1
        return {
            "question": question,
            "route": "factual",
            "route_reason": "Targeted lookup",
            "provider": "ollama",
            "model": "qwen2.5:3b",
            "llm_usage": {"provider": "ollama", "model": "qwen2.5:3b", "requests": 4, "total_tokens": 200},
            "quota_exhausted": False,
            "partial_failure": False,
            "reference": {
                "status": "sufficient",
                "is_synthetic": True,
                "answer": "8 AM",
                "relevant_spans": [],
                "passages": [],
                "queries_used": [question],
                "note": "ok",
                "discovery_ms": 1.0,
            },
            "candidates": [],
            "recommendation": {
                "status": "comparable",
                "tie": False,
                "tied_methods": [],
                "recommended_method": "hybrid",
                "reason": "ok",
                "trade_offs": "none",
            },
            "unavailable_reasons": [],
            "cached": False,
            "total_ms": 10.0,
        }

    monkeypatch.setattr(core_api, "auto_evaluate", fake_auto_eval)
    client = TestClient(create_app())

    hdr_a = {
        "X-Service-Key": svc_key,
        "X-Project-Id": "11111111-1111-4111-8111-111111111111",
    }
    hdr_b = {
        "X-Service-Key": svc_key,
        "X-Project-Id": "22222222-2222-4222-8222-222222222222",
    }

    r1 = client.post(
        "/api/core/auto-evaluate",
        headers=hdr_a,
        json={"question": "When does Orion open?", "provider": "ollama"},
    )
    assert r1.status_code == 200
    eval_id = r1.json()["_id"]
    assert r1.json()["cached"] is False
    assert calls == 1

    # Second identical request hits Mongo cache with 0 extra LLM calls
    r2 = client.post(
        "/api/core/auto-evaluate",
        headers=hdr_a,
        json={"question": "When does Orion open?", "provider": "ollama"},
    )
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["llm_usage"]["requests"] == 0
    assert calls == 1

    # Project A sees saved item; Project B is isolated
    list_a = client.get("/api/core/auto-evaluations", headers=hdr_a).json()
    list_b = client.get("/api/core/auto-evaluations", headers=hdr_b).json()
    assert len(list_a) == 1
    assert list_b == []

    # Cross-project delete fails with 404
    assert (
        client.delete(f"/api/core/auto-evaluations/{eval_id}", headers=hdr_b).status_code
        == 404
    )
    assert (
        client.delete(f"/api/core/auto-evaluations/{eval_id}", headers=hdr_a).status_code
        == 200
    )
