import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, FileText, X } from "lucide-react";
import {
  type Client,
  type DocumentPageData,
  fetchBlob,
} from "../services/core";

export type ViewerTarget = {
  docId: string;
  page: number;
  start?: number | null;
  end?: number | null;
  highlight?: string | null;
};

function renderHighlightedText(
  pageText: string,
  pageStart: number,
  targetStart?: number | null,
  targetEnd?: number | null,
  highlight?: string | null,
) {
  if (
    typeof targetStart === "number" &&
    typeof targetEnd === "number" &&
    targetEnd > pageStart &&
    targetStart < pageStart + pageText.length
  ) {
    const relStart = Math.max(0, targetStart - pageStart);
    const relEnd = Math.min(pageText.length, targetEnd - pageStart);
    return (
      <>
        {pageText.slice(0, relStart)}
        <mark className="cite-mark">{pageText.slice(relStart, relEnd)}</mark>
        {pageText.slice(relEnd)}
      </>
    );
  }
  if (highlight && highlight.length >= 4) {
    const idx = pageText.toLowerCase().indexOf(highlight.toLowerCase());
    if (idx !== -1) {
      return (
        <>
          {pageText.slice(0, idx)}
          <mark className="cite-mark">
            {pageText.slice(idx, idx + highlight.length)}
          </mark>
          {pageText.slice(idx + highlight.length)}
        </>
      );
    }
  }
  return pageText;
}

export function DocumentViewer({
  project,
  api,
  target,
  onClose,
}: {
  project: string;
  api: Client;
  target: ViewerTarget;
  onClose: () => void;
}) {
  const [page, setPage] = useState(target.page || 1);
  const [data, setData] = useState<DocumentPageData>();
  const [imageUrl, setImageUrl] = useState<string>("");
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setPage(target.page || 1);
  }, [target.docId, target.page]);

  useEffect(() => {
    let active = true;
    let objectUrl = "";
    setLoading(true);
    setErr("");
    setImageUrl("");

    async function load() {
      try {
        const info = await api<DocumentPageData>(
          `documents/${target.docId}/page/${page}`,
        );
        if (!active) return;
        setData(info);
        if (info.has_pdf) {
          const qs = target.highlight
            ? `?highlight=${encodeURIComponent(target.highlight)}`
            : "";
          objectUrl = await fetchBlob(
            project,
            `documents/${target.docId}/page/${page}/render${qs}`,
          );
          if (!active) {
            URL.revokeObjectURL(objectUrl);
            return;
          }
          setImageUrl(objectUrl);
        }
      } catch (e) {
        if (active) setErr(e instanceof Error ? e.message : "Failed to load page");
      } finally {
        if (active) setLoading(false);
      }
    }

    void load();
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [api, project, target.docId, target.highlight, page]);

  return (
    <div className="viewer-backdrop" role="dialog" aria-label="Document viewer">
      <div className="panel viewer-modal">
        <div className="row">
          <div className="tools">
            <FileText />
            <h2>{data?.name ?? "Document Viewer"}</h2>
            {data && (
              <span className="pill">
                Page {data.page} of {data.total_pages}
              </span>
            )}
            {data?.scanned && (
              <span className="pill warn">Scanned / image-heavy page</span>
            )}
          </div>
          <div className="tools">
            <button
              type="button"
              disabled={!data || page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft />
              Prev
            </button>
            <button
              type="button"
              disabled={!data || page >= data.total_pages}
              onClick={() => setPage((p) => p + 1)}
            >
              Next
              <ChevronRight />
            </button>
            <button type="button" aria-label="Close viewer" onClick={onClose}>
              <X />
            </button>
          </div>
        </div>

        {err && <p role="alert">{err}</p>}
        {loading && <p className="notice">Loading page {page}…</p>}

        {data && (
          <div className={imageUrl ? "split" : ""}>
            {imageUrl && (
              <div className="viewer-image-wrap">
                <small>Rendered PDF Page (highlighted evidence)</small>
                <img
                  src={imageUrl}
                  alt={`${data.name} page ${data.page}`}
                  className="viewer-image"
                />
              </div>
            )}
            <div>
              <small>
                Extracted Source Text · offsets {data.start}–{data.end}
              </small>
              <pre className="viewer-pre">
                {renderHighlightedText(
                  data.text,
                  data.start,
                  target.start,
                  target.end,
                  target.highlight,
                )}
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
