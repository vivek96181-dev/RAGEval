from unittest.mock import MagicMock
from uuid import uuid4

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.api import core as core_api
from app.main import create_app
from app.services import auto_eval, dataset_gen
from app.services import router as router_svc
from app.services.documents import Chunking, extract, render_pdf_page, split
from app.services.experiments import create_record, execute, request_cancel
from app.services.search import Config


def _make_multipage_pdf(pages_text: list[str], header: str = "") -> bytes:
    with pymupdf.open() as pdf:
        for text in pages_text:
            page = pdf.new_page()
            y = 40
            if header:
                page.insert_text((50, y), header)
                y += 28
            for line in text.split("\n"):
                page.insert_text((50, y), line)
                y += 18
        return pdf.tobytes()


def test_multipage_pdf_and_header_dedup_and_rendering():
    raw = _make_multipage_pdf(
        [
            "Introduction section.\nOrion observatory opens at 8 AM on weekdays.",
            "Archive section.\nThe lunar archive occupies room 402 in North Hall.",
            "Shuttle section.\nThe north shuttle departs from Gate Seven at noon.",
        ],
        header="CONFIDENTIAL LAB MANUAL",
    )
    doc = extract("manual.pdf", raw)
    assert doc["kind"] == "pdf"
    assert doc["stats"]["page_count"] == 3
    assert len(doc["pages"]) == 3
    assert "CONFIDENTIAL LAB MANUAL" not in doc["text"]
    for p in doc["pages"]:
        assert doc["text"][p["start"] : p["end"]]

    chunks = split(doc, Chunking(strategy="adaptive", size=120, overlap=20))
    assert len(chunks) >= 3
    assert all(c["text"] == doc["text"][c["start"] : c["end"]] for c in chunks)
    assert {c["page"] for c in chunks} == {1, 2, 3}

    png, coords = render_pdf_page(raw, 2, highlight_text="room 402 in North Hall")
    assert png.startswith(b"\x89PNG")
    assert len(coords) >= 1


def test_large_pdf_over_5mib_accepted_and_over_25mib_rejected():
    # Build a valid non-repaired PDF > 5 MiB using a valid embedded bitmap image + readable text
    import os

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (50, 50),
            "Large document test. Orion observatory opens at 8 AM on weekdays. "
            "The lunar archive occupies room 402 in North Hall.",
        )
        # 1400x1400 random RGB pixmap compressed as PNG produces ~5.9 MiB valid PDF stream
        w, h = 1400, 1400
        pix = pymupdf.Pixmap(pymupdf.csRGB, w, h, os.urandom(w * h * 3), False)
        page.insert_image(pymupdf.Rect(50, 100, 350, 400), stream=pix.tobytes("png"))
        large_pdf = pdf.tobytes()
    assert len(large_pdf) > 5 * 1024 * 1024
    doc = extract("large.pdf", large_pdf)
    assert "Orion observatory opens at 8 AM" in doc["text"]

    with pytest.raises(ValueError):
        extract("too_big.txt", b"a" * 26_214_401)


def test_scanned_pdf_detection():
    # Build a 2-page PDF: page 1 has text, page 2 has an image and no text
    with pymupdf.open() as pdf:
        p1 = pdf.new_page()
        p1.insert_text((50, 50), "Readable overview page with plenty of words for extraction check.")
        p2 = pdf.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
        pix.set_rect(pix.irect, (200, 200, 200))
        p2.insert_image(pymupdf.Rect(50, 50, 200, 200), stream=pix.tobytes("png"))
        mixed = pdf.tobytes()

    doc = extract("mixed.pdf", mixed)
    assert 2 in doc["stats"]["scanned_pages"]
    assert doc["warnings"]

    # Fully scanned empty PDF must be rejected
    with pymupdf.open() as pdf_empty:
        p = pdf_empty.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
        p.insert_image(pymupdf.Rect(50, 50, 200, 200), stream=pix.tobytes("png"))
        empty_bytes = pdf_empty.tobytes()
    with pytest.raises(ValueError):
        extract("scanned.pdf", empty_bytes)


@pytest.mark.parametrize(
    "question,expected_route",
    [
        ("When does Orion observatory open?", "factual"),
        ("Summarize this entire document", "whole_summary"),
        ("Summarize page 2", "section_summary"),
        ("Compare the polar lab and glacier lab retention periods", "comparison"),
        ("List all shuttle gates across the documents", "multi_section"),
        ("Explain how the archive handles student appointments", "explanation"),
    ],
)
def test_question_routing(question, expected_route):
    assert router_svc.classify_question(question)["route"] == expected_route


def test_whole_document_summarization_and_offline_handling(monkeypatch):
    raw = _make_multipage_pdf(
        [
            "Page one covers Orion observatory weekday hours at 8 AM.",
            "Page two covers North Hall room 402 lunar archive.",
            "Page three covers Gate Seven north shuttle service.",
        ]
    )
    doc = extract("guide.pdf", raw)

    def fake_chat(model, system, payload, num_predict=180):
        if "excerpts" in payload:
            return {
                "points": [
                    {"text": "Orion observatory opens at 8 AM.", "source": 1},
                    {"text": "Lunar archive is in room 402.", "source": 2},
                ]
            }
        return {
            "answer": "Orion observatory opens at 8 AM and the lunar archive is in room 402.",
            "sources": [1, 2],
        }

    monkeypatch.setattr(router_svc, "chat", fake_chat)
    res = router_svc.smart_answer(
        "test-proj",
        [doc],
        "Summarize the whole document",
        Config(size=70, overlap=10, method="bm25", generation="qwen2.5:3b"),
    )
    assert res["route"] == "whole_summary"
    assert res["analysis_scope"] == "whole_document"
    assert res["validation"] == "synthesized"
    assert "8 AM" in res["answer"]
    assert res["cited_page"] == 1

    # Offline Ollama degrades cleanly while preserving sampled passages
    monkeypatch.setattr(
        router_svc, "chat", lambda *a, **k: (_ for _ in ()).throw(ValueError("Ollama offline"))
    )
    offline = router_svc.smart_answer(
        "test-proj",
        [doc],
        "Summarize the whole document",
        Config(size=70, overlap=10, method="bm25", generation="qwen2.5:3b"),
    )
    assert offline["validation"] == "unavailable"
    assert len(offline["hits"]) >= 3


def test_auto_evaluate_and_unverifiable_metrics(monkeypatch):
    doc = extract(
        "field.txt",
        b"Orion observatory opens at 8 AM on weekdays.\n\nThe glacier laboratory keeps instrument logs for 90 days.",
    )

    def fake_chat(model, system, payload, num_predict=180):
        if "relevant_ids" in system:
            return {
                "status": "sufficient",
                "answer": "8 AM",
                "relevant_ids": [1],
                "note": "Clear weekday opening time.",
            }
        if "claim_support" in system:
            return {
                "claim_support": 1.0,
                "answer_relevance": 1.0,
                "answer_completeness": 1.0,
                "unsupported_claims": [],
                "missing_info": [],
                "explanation": "Answer matches passage verbatim.",
            }
        return {"answer": "8 AM", "source": 1}

    monkeypatch.setattr(auto_eval, "chat", fake_chat)
    monkeypatch.setattr(router_svc, "chat", fake_chat)
    monkeypatch.setattr(
        auto_eval,
        "retrieve",
        lambda project, docs, q, c, k_override=None: {
            "hits": split(doc, c),
            "index_ms": 1.0,
            "retrieval_ms": 1.0,
            "chunks": 2,
            "cold_start": False,
        },
    )
    monkeypatch.setattr(
        router_svc,
        "retrieve",
        lambda project, docs, q, c, k_override=None: {
            "hits": split(doc, c),
            "index_ms": 1.0,
            "retrieval_ms": 1.0,
            "chunks": 2,
            "cold_start": False,
        },
    )

    monkeypatch.setattr(
        auto_eval,
        "_warm_median_retrieval_ms",
        lambda *a, **k: 1.0,
    )

    out = auto_eval.auto_evaluate(
        "test-proj",
        [doc],
        "When does Orion observatory open on weekdays?",
        Config(method="hybrid", generation="qwen2.5:3b"),
    )
    assert len(out["candidates"]) == 3
    assert {c["method"] for c in out["candidates"]} == {"dense", "bm25", "hybrid"}
    # Equivalent quality across all 3 mocked candidates -> reports comparable tie
    assert out["recommendation"]["status"] == "comparable"
    assert out["recommendation"]["tie"] is True
    assert out["reference"]["is_synthetic"] is True

    # Offline judge -> unverifiable model-assisted metrics must be None (N/A), never fabricated
    monkeypatch.setattr(
        auto_eval, "chat", lambda *a, **k: (_ for _ in ()).throw(ValueError("Offline"))
    )
    monkeypatch.setattr(
        router_svc, "chat", lambda *a, **k: (_ for _ in ()).throw(ValueError("Offline"))
    )
    offline_out = auto_eval.auto_evaluate(
        "test-proj",
        [doc],
        "When does Orion observatory open on weekdays?",
        Config(method="bm25", generation="qwen2.5:3b"),
    )
    for c in offline_out["candidates"]:
        assert c["assessment"]["claim_support"] is None
        assert c["assessment"]["answer_relevance"] is None
        assert c["assessment"]["explanation"]
    assert offline_out["recommendation"]["recommended_method"] is None


def test_auto_dataset_generation_verifies_quotes_and_rejects_fabrications(monkeypatch):
    raw = _make_multipage_pdf(
        [
            "Orion observatory opens at 8 AM on weekdays.",
            "The glacier laboratory keeps instrument logs for 90 days.",
        ]
    )
    doc = extract("campus.pdf", raw)

    def fake_chat(model, system, payload, num_predict=650):
        return {
            "items": [
                {
                    "category": "factual",
                    "question": "When does Orion observatory open on weekdays?",
                    "expected": "8 AM",
                    "quote": "Orion observatory opens at 8 AM on weekdays.",
                    "excerpt_index": 0,
                    "unanswerable": False,
                },
                {
                    "category": "factual",
                    "question": "Duplicate: When does Orion observatory open on weekdays?",
                    "expected": "8 AM",
                    "quote": "Orion observatory opens at 8 AM on weekdays.",
                    "excerpt_index": 0,
                    "unanswerable": False,
                },
                {
                    "category": "factual",
                    "question": "What color is the observatory roof?",
                    "expected": "Blue",
                    "quote": "This fabricated quote does not exist anywhere in the PDF.",
                    "excerpt_index": 0,
                    "unanswerable": False,
                },
                {
                    "category": "unanswerable",
                    "question": "What is the observatory director's phone number?",
                    "expected": "Insufficient context",
                    "quote": "",
                    "excerpt_index": 0,
                    "unanswerable": True,
                },
            ]
        }

    monkeypatch.setattr(dataset_gen, "chat", fake_chat)
    ds = dataset_gen.generate_dataset("test-proj", [doc], "Auto test", count=5)
    assert ds["synthetic"] is True
    assert len(ds["items"]) == 2  # Duplicate and fabricated quote removed!
    assert ds["items"][0]["spans"][0]["page"] == 1
    assert doc["text"][ds["items"][0]["spans"][0]["start"] : ds["items"][0]["spans"][0]["end"]] == (
        "Orion observatory opens at 8 AM on weekdays."
    )
    assert ds["items"][1]["unanswerable"] is True


def test_experiment_cancellation():
    doc = extract("a.txt", b"Orion opens at 8 AM.")
    dataset = {
        "_id": str(uuid4()),
        "name": "Cancel test",
        "version": "v1",
        "items": [
            {
                "question": "When?",
                "expected": "8 AM",
                "spans": [{"document": doc["_id"], "start": 0, "end": 18, "grade": 1}],
            }
        ],
    }
    cfg = Config(method="bm25", generation="none")
    rec = create_record(dataset, [doc], cfg)
    request_cancel(rec["_id"])
    db = MagicMock()
    db.name = "cancel_db"
    execute(db, rec, dataset, [doc], cfg)
    assert db.experiments.update_one.call_args.args[1]["$set"]["status"] == "cancelled"


def test_new_routes_require_service_key():
    client = TestClient(create_app())
    for method, path in [
        ("GET", "/api/core/index-status"),
        ("GET", "/api/core/documents/abc/page/1"),
        ("GET", "/api/core/documents/abc/page/1/render"),
        ("POST", "/api/core/smart-ask"),
        ("POST", "/api/core/auto-evaluate"),
        ("POST", "/api/core/datasets/generate"),
        ("POST", "/api/core/experiments/batch"),
        ("POST", "/api/core/experiments/abc/cancel"),
    ]:
        resp = client.request(method, path)
        assert resp.status_code in (401, 403), (method, path, resp.status_code)
    assert isinstance(core_api.slots._initial_value, int)


def test_claim_verification_catches_conflated_times(monkeypatch):
    hits = [
        {
            "document": "d1",
            "name": "guide.pdf",
            "page": 1,
            "start": 0,
            "end": 180,
            "text": (
                "Orion observatory opens at 8 AM on weekdays. The last entry is at 4 PM. "
                "At weekends Orion observatory opens at 10 AM and closes at 6 PM. "
                "The Orion visitor centre opens at 7 AM every day."
            ),
        }
    ]
    # Simulate an unrecoverable conflated claim ("7 AM to 4 PM on weekends")
    monkeypatch.setattr(
        router_svc,
        "chat",
        lambda *a, **k: {"supported": False, "corrected": ""},
    )
    res = router_svc.verify_and_refine_claims(
        "Orion observatory operates from 7 AM to 4 PM on weekends. The Orion visitor centre opens at 7 AM every day.",
        hits,
        preferred_ids=[1],
        model="qwen2.5:3b",
    )
    assert len(res["unverified_claims"]) == 1
    assert "7 AM to 4 PM on weekends" in res["unverified_claims"][0]["text"]
    assert "visitor centre opens at 7 AM every day" in res["answer"]

    # Simulate bounded correction fixing the conflated claim
    monkeypatch.setattr(
        router_svc,
        "chat",
        lambda *a, **k: {
            "supported": True,
            "corrected": "At weekends Orion observatory opens at 10 AM and closes at 6 PM.",
        },
    )
    fixed = router_svc.verify_and_refine_claims(
        "Orion observatory operates from 7 AM to 4 PM on weekends.",
        hits,
        preferred_ids=[1],
        model="qwen2.5:3b",
    )
    assert fixed["corrected"] is True
    assert not fixed["unverified_claims"]
    assert "10 AM" in fixed["answer"]


def test_summary_scope_distinguishes_complete_vs_sampled(monkeypatch):
    small_raw = _make_multipage_pdf(
        [
            "Orion observatory opens at 8 AM on weekdays.",
            "Lunar archive occupies room 402 in North Hall.",
        ]
    )
    small_doc = extract("small.pdf", small_raw)
    small_res = router_svc.smart_answer(
        "proj", [small_doc], "Summarize the whole document", Config(method="bm25", generation="none")
    )
    assert small_res["coverage_mode"] == "complete"
    assert "complete document" in small_res["scope_detail"].lower()

    # Large multi-chunk doc (> 12 chunks) must report representative sampling
    many_paras = "\n\n".join(f"Section {i}: Unique factual entry number {i} for testing." for i in range(1, 22))
    big_doc = extract("many.txt", many_paras.encode())
    big_res = router_svc.smart_answer(
        "proj",
        [big_doc],
        "Summarize the whole document",
        Config(size=80, overlap=10, method="bm25", generation="none"),
    )
    assert big_res["coverage_mode"] == "sampled"
    assert "representative sampling" in big_res["scope_detail"].lower()


def test_provisional_reference_deterministic_fallback_and_unanswerable(monkeypatch):
    doc = extract(
        "field.txt",
        b"Orion observatory opens at 8 AM on weekdays.\n\nThe lunar archive occupies room 402 in North Hall.",
    )
    # Simulate REF_PROMPT conservatively returning insufficient, then EXTRACT_REF_PROMPT succeeding
    calls = []

    def fake_chat(model, system, payload, num_predict=180):
        calls.append(system)
        if "relevant_ids" in system:
            return {"status": "insufficient", "answer": "", "relevant_ids": [], "note": "Unsure"}
        return {"answer": "room 402 in North Hall", "source": 1}

    monkeypatch.setattr(auto_eval, "chat", fake_chat)
    ref = auto_eval.discover_reference_evidence(
        "proj",
        [doc],
        "Which room houses the lunar archive?",
        Config(method="bm25", generation="qwen2.5:3b"),
    )
    assert ref["status"] == "sufficient"
    assert ref["reference_source"] == "deterministic_sentence_match"
    assert len(ref["relevant_spans"]) >= 1
    assert ref["answer"] == "room 402 in North Hall"

    # Truly unanswerable question has no sentence match -> stays insufficient with empty spans
    unans = auto_eval.discover_reference_evidence(
        "proj",
        [doc],
        "What is the observatory director's phone number?",
        Config(method="bm25", generation="qwen2.5:3b"),
    )
    assert unans["status"] == "insufficient"
    assert unans["relevant_spans"] == []


def test_recommendation_identifies_quality_tie_and_comparable():
    def cand(method: str, med_ret: float, gen_ms: float | None):
        return {
            "method": method,
            "result": {
                "validation": "verified",
                "retrieval_ms": med_ret,
                "generation_ms": gen_ms,
                "total_ms": med_ret + (gen_ms or 0),
            },
            "assessment": {
                "claim_support": 1.0,
                "citation_validity": 1.0,
                "answer_relevance": 1.0,
                "answer_completeness": 1.0,
                "estimated_retrieval_coverage": 1.0,
                "median_retrieval_ms": med_ret,
                "generation_ms": gen_ms,
                "cold_start": False,
            },
        }

    # Equivalent quality + noisy ~30ms generation jitter -> comparable (quality tie)
    rec = auto_eval.recommend_candidate(
        [cand("dense", 5.2, 310.0), cand("bm25", 0.2, 295.0), cand("hybrid", 5.4, 290.0)],
        {"status": "sufficient"},
    )
    assert rec["status"] == "comparable"
    assert rec["tie"] is True
    assert rec["recommended_method"] is None
    assert "quality tie" in rec["reason"].casefold()

    # Retrieval-only mode with meaningful median latency difference -> identifies tie & recommends faster
    ret_rec = auto_eval.recommend_candidate(
        [cand("dense", 6.0, None), cand("bm25", 0.2, None), cand("hybrid", 6.5, None)],
        {"status": "sufficient"},
    )
    assert ret_rec["status"] == "recommended"
    assert ret_rec["tie"] is True
    assert ret_rec["recommended_method"] == "bm25"


def test_auto_dataset_stage2_rejects_false_unanswerable_and_expands_quotes(monkeypatch):
    doc = extract(
        "guide.txt",
        b"At weekends Orion observatory opens at 10 AM and closes at 6 PM.\n\n"
        b"The lunar archive occupies room 402 in North Hall. It contains mission transcripts.",
    )

    def fake_chat(model, system, payload, num_predict=650):
        if "items" in system:
            return {
                "items": [
                    {
                        "category": "factual",
                        "question": "When does Orion observatory open at weekends?",
                        "expected": "10 AM",
                        "quote": "At weekends Orion observatory opens",  # truncated!
                        "excerpt_index": 0,
                        "unanswerable": False,
                    },
                    {
                        "category": "factual",
                        "question": "When does it open?",  # ambiguous pronoun!
                        "expected": "10 AM",
                        "quote": "At weekends Orion observatory opens",
                        "excerpt_index": 0,
                        "unanswerable": False,
                    },
                    {
                        "category": "unanswerable",
                        "question": "What is the purpose of the lunar archive?",  # false unanswerable!
                        "expected": "Insufficient context",
                        "quote": "",
                        "excerpt_index": 0,
                        "unanswerable": True,
                    },
                    {
                        "category": "unanswerable",
                        "question": "What is the observatory director's phone number?",
                        "expected": "Insufficient context",
                        "quote": "",
                        "excerpt_index": 0,
                        "unanswerable": True,
                    },
                ]
            }
        if "answerable" in system:
            q = payload["question"]
            return {"answerable": "lunar archive" in q.casefold(), "reason": "Checked"}
        return {"valid": True, "expected": "10 AM"}

    monkeypatch.setattr(dataset_gen, "chat", fake_chat)
    ds = dataset_gen.generate_dataset("proj-stage2", [doc], "Stage 2 verified", count=6)
    assert ds["verification_summary"]["rejected_ambiguous"] >= 1
    assert ds["verification_summary"]["rejected_false_unanswerable"] >= 1
    assert len(ds["items"]) == 2
    span = ds["items"][0]["spans"][0]
    assert doc["text"][span["start"] : span["end"]] == (
        "At weekends Orion observatory opens at 10 AM and closes at 6 PM."
    )


def test_upload_bounds_near_25mib_and_above_25mib(monkeypatch):
    import os

    # Build a representative valid ~23.5 MiB PDF (< 25 MiB limit = 26,214,400 bytes)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), "Near-limit 25 MiB PDF check. Orion observatory opens at 8 AM.")
        w, h = 2850, 2850
        pix = pymupdf.Pixmap(pymupdf.csRGB, w, h, os.urandom(w * h * 3), False)
        page.insert_image(pymupdf.Rect(50, 100, 350, 400), stream=pix.tobytes("png"))
        near_25 = pdf.tobytes()

    assert 20 * 1024 * 1024 < len(near_25) <= 26_214_400
    doc = extract("near25.pdf", near_25)
    assert "Orion observatory opens at 8 AM" in doc["text"]

    # Reject > 25 MiB at both gateway middleware and extractor
    client = TestClient(create_app())
    resp = client.post(
        "/api/core/documents?name=over.txt",
        headers={"Content-Length": "26214401"},
        content=b"",
    )
    assert resp.status_code == 413
    with pytest.raises(ValueError):
        extract("over.pdf", near_25 + b"\x00" * (26_214_401 - len(near_25)))

    # Distinguish page-count limit (> 500 pages) from byte limit
    with pymupdf.open() as big_pages_pdf:
        for i in range(501):
            big_pages_pdf.new_page().insert_text((50, 50), f"Page {i}")
        too_many_pages = big_pages_pdf.tobytes()
    assert len(too_many_pages) < 5 * 1024 * 1024
    with pytest.raises(ValueError):
        extract("501pages.pdf", too_many_pages)
