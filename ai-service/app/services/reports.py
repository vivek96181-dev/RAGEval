import csv
import io
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate


def safe(value):
    if isinstance(value, str) and (
        value.startswith(("\t", "\r"))
        or value.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
    ):
        return "'" + value
    return value


def csv_report(run: dict) -> str:
    stream = io.StringIO()
    meta = {
        k: run.get(k)
        for k in [
            "_id",
            "name",
            "created",
            "status",
            "duration_ms",
            "dataset_version",
            "corpus_version",
            "methodology",
            "error",
        ]
    }
    meta.update(run["config"])
    meta.update({"mean_" + k: v for k, v in run.get("metrics", {}).items()})
    keys = "number question expected answer citation validation warning rejected precision recall mrr ndcg exact f1 abstention retrieval_ms generation_ms total_ms".split()
    writer = csv.DictWriter(stream, fieldnames=[*meta, *keys])
    writer.writeheader()
    for row in run["rows"] or [{}]:
        values = {**meta, **{key: row.get(key) for key in keys}}
        writer.writerow({k: safe(v) for k, v in values.items()})
    return stream.getvalue()


def pdf_report(run: dict) -> bytes:
    buffer = io.BytesIO()
    page = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=62,
        bottomMargin=48,
        title="RAGEval experiment",
    )

    def header(canvas, doc):
        canvas.setFillColor(HexColor("#141D2E"))
        canvas.rect(0, 800, A4[0], 42, fill=1, stroke=0)
        canvas.setFillColorRGB(1, 1, 1)
        canvas.setFont("Helvetica-Bold", 12)
        canvas.drawString(46, 816, "RAGEval     /     Experiment report")
        canvas.setFillColor(HexColor("#475569"))
        canvas.setFont("Helvetica", 9)
        canvas.drawString(48, 28, run["_id"])
        canvas.drawRightString(545, 28, f"Page {doc.page}")

    story = []

    def line(text: str, title=False):
        style = ParagraphStyle(
            "row",
            fontName="Helvetica-Bold" if title else "Helvetica",
            fontSize=12 if title else 10,
            leading=15,
            spaceBefore=9 if title else 2,
            keepWithNext=title,
            textColor=HexColor("#6340BC" if title else "#17233A"),
        )
        story.append(Paragraph(escape(" ".join(text.split())), style))

    line(run["name"], True)
    line(
        f"{run['created']} | {run['status']} | {run['progress']}/{run['total']} questions | Duration (ms) {run.get('duration_ms', 'n/a')}"
    )
    if run.get("error"):
        line(run["error"])
    for k in ("dataset_version", "corpus_version"):
        line(k + "  " + run[k])
    line("Configuration", True)
    line("  |  ".join(f"{k}: {v}" for k, v in run["config"].items()))
    line("Question means (latency in milliseconds)", True)
    line(
        "  |  ".join(
            k + ": " + ("n/a" if v is None else str(round(v, 4)))
            for k, v in run.get("metrics", {}).items()
        )
        or "Unavailable"
    )
    line("Method & limitations", True)
    line(run["methodology"])
    line(
        "Verified means the cited passage contains the answer. Relevance and correctness require review."
    )
    for r in run["rows"]:
        line(f"{r['number']}. {r['question']}", True)
        line(
            f"Expected: {r['expected']} | Answer: {r['answer'] or 'n/a'} | {r['validation']}"
        )
        line(
            f"Recall: {r.get('recall', 'n/a')} | Exact: {r.get('exact', 'n/a')} | Abstention: {r.get('abstention', 'n/a')} | Retrieval: {r['retrieval_ms']} ms | Generation (ms): {r['generation_ms'] if r['generation_ms'] is not None else 'n/a'}"
        )
        if r.get("warning"):
            line(r["warning"])
    page.build(story, onFirstPage=header, onLaterPages=header)
    return buffer.getvalue()
