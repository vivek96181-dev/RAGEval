import re
import shutil
from collections import Counter
from hashlib import sha256
from typing import Literal
from uuid import uuid4

import pymupdf
from pydantic import BaseModel, Field, model_validator

from app.core.settings import Settings


class Chunking(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence", "adaptive"] = "adaptive"
    size: int = Field(380, ge=16, le=4096)
    overlap: int = Field(60, ge=0)

    @model_validator(mode="after")
    def valid(self):
        if self.overlap >= self.size:
            raise ValueError("Overlap must be smaller than size")
        return self


def _normalize_page_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).rstrip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _strip_repeated_edges(page_texts: list[str]) -> list[str]:
    """Safely remove repetitive short headers/footers across multi-page PDFs."""
    if len(page_texts) < 3:
        return page_texts

    def sig(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    top_counts = Counter()
    bot_counts = Counter()
    splits = [p.split("\n") for p in page_texts]
    for lines in splits:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if len(non_empty) >= 2:
            if len(non_empty[0]) <= 90:
                top_counts[sig(non_empty[0])] += 1
            if len(non_empty[-1]) <= 90:
                bot_counts[sig(non_empty[-1])] += 1

    threshold = max(3, int(len(page_texts) * 0.6))
    common_tops = {k for k, v in top_counts.items() if v >= threshold}
    common_bots = {k for k, v in bot_counts.items() if v >= threshold}

    cleaned = []
    for lines in splits:
        non_empty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        if len(non_empty_idx) >= 2:
            first_i = non_empty_idx[0]
            last_i = non_empty_idx[-1]
            if sig(lines[first_i]) in common_tops:
                lines[first_i] = ""
            if last_i != first_i and sig(lines[last_i]) in common_bots:
                lines[last_i] = ""
        cleaned.append(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())
    return cleaned


def extract(
    name: str,
    data: bytes,
    max_bytes: int | None = None,
    max_chars: int | None = None,
    max_pages: int | None = None,
) -> dict:
    cfg = Settings()
    byte_limit = max_bytes if max_bytes is not None else cfg.max_upload_bytes
    char_limit = max_chars if max_chars is not None else cfg.max_extracted_chars
    page_limit = max_pages if max_pages is not None else cfg.max_pdf_pages

    name = re.split(r"[/\\]", name)[-1]
    if not re.fullmatch(r"[\w .()-]{1,120}\.(pdf|md|txt|markdown)", name, re.I):
        raise ValueError("Use a simple PDF, TXT or Markdown filename")
    if not 0 < len(data) <= byte_limit:
        mib = round(byte_limit / (1024 * 1024), 1)
        raise ValueError(f"File must be nonempty and at most {mib:g} MiB")

    is_pdf = name.lower().endswith(".pdf")
    warnings: list[str] = []
    scanned_pages: list[int] = []
    raw_pages: list[dict] = []
    has_tesseract = bool(shutil.which("tesseract"))

    try:
        if is_pdf:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if (
                    not pdf.is_pdf
                    or pdf.is_repaired
                    or pdf.needs_pass
                    or len(pdf) > page_limit
                ):
                    raise ValueError()
                total_len = 0
                for idx, page in enumerate(pdf, 1):
                    blocks = page.get_text("blocks", sort=True)
                    block_texts = [
                        b[4].strip() for b in blocks if len(b) >= 5 and b[6] == 0 and b[4].strip()
                    ]
                    page_text = _normalize_page_text("\n\n".join(block_texts))
                    images = len(page.get_images(full=False))
                    words = len(page_text.split())
                    is_scanned = (words < 15 and images > 0) or (
                        len(page_text) < 20 and images > 0
                    )
                    if is_scanned and has_tesseract:
                        try:
                            tp = page.get_textpage_ocr(flags=0, full=True)
                            ocr_text = _normalize_page_text(page.get_text("text", textpage=tp))
                            if len(ocr_text.split()) > words:
                                page_text = ocr_text
                                words = len(page_text.split())
                                is_scanned = False
                        except Exception:
                            pass
                    if is_scanned:
                        scanned_pages.append(idx)
                    total_len += len(page_text)
                    if total_len > char_limit:
                        raise ValueError()
                    raw_pages.append(
                        {
                            "page": idx,
                            "text": page_text,
                            "images": images,
                            "scanned": is_scanned,
                        }
                    )
        else:
            decoded = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            if len(decoded) > char_limit:
                raise ValueError()
            raw_pages.append(
                {
                    "page": 1,
                    "text": decoded,
                    "images": 0,
                    "scanned": False,
                }
            )
    except Exception as exc:
        raise ValueError(
            f"Invalid UTF-8 or unreadable PDF (maximum {page_limit} pages, {char_limit:,} characters)"
        ) from exc

    if is_pdf:
        cleaned_texts = _strip_repeated_edges([p["text"] for p in raw_pages])
        for p, cleaned in zip(raw_pages, cleaned_texts):
            p["text"] = cleaned

    pages: list[dict] = []
    parts: list[str] = []
    cursor = 0
    for p in raw_pages:
        content = p["text"]
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(content)
        cursor += len(content)
        pages.append(
            {
                "page": p["page"],
                "start": start,
                "end": cursor,
                "characters": len(content),
                "words": len(content.split()),
                "images": p["images"],
                "scanned": p["scanned"],
            }
        )

    text = "".join(parts)
    if (
        len(re.sub(r"\s+", "", text)) < 3
        or re.search(r"[\x00-\x08\x0e-\x1f]", text)
        or len(text) > char_limit
    ):
        raise ValueError(
            f"No meaningful extractable text found (up to {char_limit:,} characters; OCR unavailable)"
            if is_pdf and scanned_pages
            else f"Expected readable text up to {char_limit} characters. OCR unavailable"
        )

    if is_pdf and len(re.sub(r"\s+", "", text)) < 25 and scanned_pages:
        raise ValueError(
            "PDF contains almost no extractable text (scanned pages detected; OCR unavailable)"
        )

    if scanned_pages:
        preview = ", ".join(str(p) for p in scanned_pages[:10])
        suffix = "..." if len(scanned_pages) > 10 else ""
        warnings.append(
            f"Scanned or image-heavy pages detected (pages {preview}{suffix}); OCR {'used' if has_tesseract else 'unavailable'}."
        )

    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    stats = {
        "page_count": len(pages),
        "word_count": len(text.split()),
        "line_count": text.count("\n") + 1,
        "paragraph_count": len(paragraphs),
        "character_count": len(text),
        "scanned_pages": scanned_pages,
        "needs_ocr": bool(scanned_pages) and not has_tesseract,
        "warnings": warnings,
    }

    return dict(
        _id=str(uuid4()),
        name=name,
        kind="pdf" if is_pdf else "text",
        version=sha256(text.encode()).hexdigest(),
        text=text,
        characters=len(text),
        bytes=len(data),
        pages=pages,
        stats=stats,
        warnings=warnings,
    )


def page_for_offset(doc: dict, start: int, end: int | None = None) -> tuple[int, int]:
    pages = doc.get("pages") or []
    if not pages:
        return (1, 1)
    target_end = end if end is not None else start + 1
    matched = [
        p["page"]
        for p in pages
        if p["end"] > start and p["start"] < max(start + 1, target_end)
    ]
    if not matched:
        for p in pages:
            if start <= p["end"]:
                return (p["page"], p["page"])
        return (pages[-1]["page"], pages[-1]["page"])
    return (matched[0], matched[-1])


def paragraph_for_offset(doc: dict, start: int, end: int) -> str:
    text = doc.get("text", "")
    if not text:
        return ""
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    left = text.rfind("\n\n", 0, start)
    p_start = 0 if left == -1 else left + 2
    right = text.find("\n\n", end)
    p_end = len(text) if right == -1 else right
    return text[p_start:p_end].strip()


def render_pdf_page(
    pdf_bytes: bytes, page_num: int, highlight_text: str | None = None
) -> tuple[bytes, list[dict]]:
    """Render a 1-based PDF page as PNG and highlight matching text coordinates."""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        if page_num < 1 or page_num > len(pdf):
            raise ValueError("Page out of range")
        page = pdf[page_num - 1]
        coords: list[dict] = []
        if highlight_text:
            snippets = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", highlight_text)
                if len(s.strip()) >= 8
            ]
            if not snippets and highlight_text.strip():
                snippets = [highlight_text.strip()]
            rects = []
            for snippet in snippets[:5]:
                found = page.search_for(snippet[:160])
                if not found and len(snippet) > 40:
                    found = page.search_for(snippet[:60])
                rects.extend(found)
            for rect in rects[:20]:
                annot = page.add_highlight_annot(rect)
                annot.set_colors(stroke=(1, 0.88, 0.25))
                annot.update()
                coords.append(
                    {
                        "x0": round(rect.x0, 2),
                        "y0": round(rect.y0, 2),
                        "x1": round(rect.x1, 2),
                        "y1": round(rect.y1, 2),
                    }
                )
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False)
        return pix.tobytes("png"), coords


def _window_split(doc: dict, c: Chunking, max_windows: int = 10000) -> list[dict]:
    text = doc["text"]
    result = []
    start = 0
    windows = 0
    while start < len(text):
        windows += 1
        if windows > max_windows:
            raise ValueError("Too many windows. Increase size or reduce overlap")
        end = min(len(text), start + c.size)
        if c.strategy != "fixed" and end < len(text):
            boundaries = [r"(?<=[.!?])\s+"]
            if c.strategy in ("recursive", "adaptive"):
                boundaries = [r"\n\n", r"\n", *boundaries, r"\s+"]
            for pattern in boundaries:
                cuts = [
                    m.end()
                    for m in re.finditer(pattern, text[start:end])
                    if m.end() > c.overlap
                ]
                if cuts:
                    end = start + cuts[-1]
                    break
        passage = text[start:end]
        if passage.strip():
            p_start, p_end = page_for_offset(doc, start, end)
            result.append(
                dict(
                    document=doc["_id"],
                    name=doc["name"],
                    start=start,
                    end=end,
                    page=p_start,
                    page_end=p_end,
                    text=passage,
                    words=len(passage.split()),
                )
            )
        if end == len(text):
            break
        start = end - c.overlap
    return result


def _adaptive_split(doc: dict, c: Chunking, max_windows: int = 10000) -> list[dict]:
    """Page-respecting, paragraph-preserving adaptive chunking with exact source offsets."""
    text = doc["text"]
    pages = doc.get("pages") or [{"page": 1, "start": 0, "end": len(text)}]
    chunks: list[dict] = []

    def emit(s: int, e: int):
        if len(chunks) >= max_windows:
            raise ValueError("Too many windows. Increase size or reduce overlap")
        passage = text[s:e]
        if passage.strip():
            p_start, p_end = page_for_offset(doc, s, e)
            chunks.append(
                dict(
                    document=doc["_id"],
                    name=doc["name"],
                    start=s,
                    end=e,
                    page=p_start,
                    page_end=p_end,
                    text=passage,
                    words=len(passage.split()),
                )
            )

    for page_meta in pages:
        pg_s = page_meta["start"]
        pg_e = page_meta["end"]
        pg_text = text[pg_s:pg_e]
        if not pg_text.strip():
            continue
        para_spans = [
            (pg_s + m.start(), pg_s + m.end())
            for m in re.finditer(r"(?:[^\n]|\n(?!\s*\n))+", pg_text)
            if pg_text[m.start() : m.end()].strip()
        ]
        if not para_spans:
            continue

        cur_start: int | None = None
        cur_end = 0
        for p_start, p_end in para_spans:
            if p_end - p_start > c.size:
                if cur_start is not None:
                    emit(cur_start, cur_end)
                    cur_start = None
                sub = Chunking(strategy="recursive", size=c.size, overlap=c.overlap)
                sub_doc = dict(doc, text=text[p_start:p_end])
                for item in _window_split(sub_doc, sub, max_windows=max_windows):
                    emit(p_start + item["start"], p_start + item["end"])
                continue

            if cur_start is None:
                cur_start, cur_end = p_start, p_end
            elif p_end - cur_start <= c.size:
                cur_end = p_end
            else:
                emit(cur_start, cur_end)
                cur_start, cur_end = p_start, p_end

        if cur_start is not None:
            emit(cur_start, cur_end)

    return chunks


def split(doc: dict, c: Chunking) -> list[dict]:
    if c.strategy == "adaptive":
        return _adaptive_split(doc, c)
    return _window_split(doc, c)
