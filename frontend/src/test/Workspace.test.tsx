// @vitest-environment jsdom
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { it, vi, expect, afterEach } from "vitest";
import { Workspace } from "../pages/Workspace";
import { App } from "../App";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
function mount(page: string) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (url.endsWith("/ask"))
        return Response.json({ error: "No corpus" }, { status: 400 });
      return Response.json(
        url.endsWith("/documents")
          ? [{ _id: "id", name: "file.txt", characters: 20, bytes: 20 }]
          : [],
      );
    }),
  );
  render(
    <Workspace
      page={page}
      project={{ _id: "project", name: "Project" }}
      email="test@example.org"
    />,
  );
}
it("shows a query error", async () => {
  mount("RAG Playground");
  fireEvent.change(await screen.findByRole("textbox", { name: "Question" }), {
    target: { value: "where" },
  });
  fireEvent.click(screen.getByText("Run query"));
  expect(await screen.findByText("No corpus")).toBeTruthy();
});
it("lists project documents via Express", async () => {
  mount("Documents");
  expect(await screen.findByText("file.txt")).toBeTruthy();
  expect(fetch).toHaveBeenCalledWith(
    expect.stringContaining("/documents"),
    expect.objectContaining({
      credentials: "include",
      headers: expect.objectContaining({ "X-Project-Id": "project" }),
    }),
  );
});
it("requires a session before showing workspaces", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValue(
        Response.json({ error: "Sign in required" }, { status: 401 }),
      ),
  );
  render(<App />);
  fireEvent.click(await screen.findByText("Create account"));
  expect(screen.getByText("Register")).toBeTruthy();
  expect(screen.queryByText("Documents")).toBeNull();
});

it("navigates between authenticated pages with the URL", async () => {
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      Response.json(
        url.endsWith("/me")
          ? {
              email: "example@example.org",
              projects: [{ _id: "p", name: "Test project" }],
            }
          : url.endsWith("/ready")
            ? { ready: true, ai: true, mongodb: true }
            : [],
      ),
    ),
  );
  render(<App />);
  fireEvent.click(await screen.findByRole("link", { name: "Documents" }));
  expect(
    await screen.findByRole("heading", { name: "Documents" }),
  ).toBeTruthy();
  expect(location.hash).toBe("#documents");
});

it("defaults Smart Workspace to Auto Evaluate and supports Quick Answer", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (url.endsWith("/documents"))
        return Response.json([
          { _id: "doc1", name: "guide.pdf", characters: 100, bytes: 100 },
        ]);
      if (url.endsWith("/index-status"))
        return Response.json({ status: "ready", chunks: 4 });
      if (url.endsWith("/smart-ask"))
        return Response.json({
          answer: "8 AM",
          hits: [
            {
              document: "doc1",
              name: "guide.pdf",
              text: "Orion opens at 8 AM.",
              start: 0,
              end: 20,
              page: 1,
              score: 0.9,
            },
          ],
          citation: 1,
          citations: [1],
          retrieval_ms: 4.2,
          generation_ms: 120.5,
          total_ms: 125.1,
          chunks: 4,
          validation: "verified",
          route: "factual",
          analysis_scope: "top_k_passages",
          cited_document: "doc1",
          cited_document_name: "guide.pdf",
          cited_page: 1,
          cited_start: 0,
          cited_end: 20,
          cited_sentence: "Orion opens at 8 AM.",
          citation_match: true,
          context_ids: [1],
          context_bytes: 30,
        });
      if (url.endsWith("/auto-evaluate"))
        return Response.json({
          question: "When does Orion open?",
          route: "factual",
          route_reason: "Targeted lookup",
          provider: "ollama",
          model: "qwen2.5:3b",
          total_ms: 250,
          reference: {
            status: "sufficient",
            is_synthetic: true,
            answer: "8 AM",
            relevant_spans: [],
            passages: [],
            queries_used: ["When does Orion open?"],
            note: "Provisional reference synthesized.",
            discovery_ms: 10,
          },
          candidates: [
            {
              method: "dense",
              config: {},
              result: {
                answer: "8 AM",
                hits: [],
                citation: 1,
                retrieval_ms: 4,
                generation_ms: 95,
                total_ms: 99,
                chunks: 4,
                validation: "verified",
                context_ids: [1],
                context_bytes: 20,
              },
              assessment: {
                is_provisional: true,
                estimated_evidence_relevance: 0.85,
                estimated_retrieval_coverage: 1,
                citation_validity: 1,
                claim_support: 1,
                answer_relevance: 1,
                answer_completeness: 1,
                agreement_with_reference: 1,
                unsupported_claims: [],
                missing_info: [],
                explanation: "Supported",
                retrieval_ms: 4,
                generation_ms: 95,
                total_ms: 99,
              },
            },
            {
              method: "bm25",
              config: {},
              result: {
                answer: "8 AM",
                hits: [],
                citation: 1,
                retrieval_ms: 2,
                generation_ms: 90,
                total_ms: 92,
                chunks: 4,
                validation: "verified",
                context_ids: [1],
                context_bytes: 20,
              },
              assessment: {
                is_provisional: true,
                estimated_evidence_relevance: 0.8,
                estimated_retrieval_coverage: 1,
                citation_validity: 1,
                claim_support: 1,
                answer_relevance: 1,
                answer_completeness: 1,
                agreement_with_reference: 1,
                unsupported_claims: [],
                missing_info: [],
                explanation: "Supported",
                retrieval_ms: 2,
                generation_ms: 90,
                total_ms: 92,
              },
            },
            {
              method: "hybrid",
              config: {},
              result: {
                answer: "8 AM",
                hits: [],
                citation: 1,
                retrieval_ms: 5,
                generation_ms: 100,
                total_ms: 105,
                chunks: 4,
                validation: "verified",
                context_ids: [1],
                context_bytes: 20,
              },
              assessment: {
                is_provisional: true,
                estimated_evidence_relevance: 0.9,
                estimated_retrieval_coverage: 1,
                citation_validity: 1,
                claim_support: 1,
                answer_relevance: 1,
                answer_completeness: 1,
                agreement_with_reference: 1,
                unsupported_claims: [],
                missing_info: [],
                explanation: "Supported",
                retrieval_ms: 5,
                generation_ms: 100,
                total_ms: 105,
              },
            },
          ],
          recommendation: {
            recommended_method: "hybrid",
            reason: "HYBRID ranked highest on claim support 1.00.",
            trade_offs: "Winner also achieved lowest latency.",
          },
        });
      return Response.json([]);
    }),
  );
  render(
    <Workspace
      page="Smart Workspace"
      project={{ _id: "project", name: "Project" }}
      email="test@example.org"
    />,
  );
  fireEvent.change(await screen.findByRole("textbox", { name: "Question" }), {
    target: { value: "When does Orion open?" },
  });
  fireEvent.click(
    screen.getByText("Auto Evaluate (Dense · BM25 · Hybrid)"),
  );
  expect(await screen.findByText("Recommended: HYBRID")).toBeTruthy();
  expect(
    screen.getByText("Candidate Answers (Dense vs. BM25 vs. Hybrid)"),
  ).toBeTruthy();

  fireEvent.click(screen.getByRole("tab", { name: "Quick Answer" }));
  fireEvent.click(screen.getByText("Get Quick Answer"));
  expect(await screen.findByText(/Citation matched/)).toBeTruthy();
});

it("enforces explicit consent for Groq Cloud and supports cancelling evaluation", async () => {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/providers")) {
      return Response.json({
        default_provider: "ollama",
        request_timeout_s: 45,
        max_retries: 1,
        providers: {
          ollama: {
            id: "ollama",
            label: "Local Ollama",
            description: "Local",
            local_only: true,
            available: true,
            default_model: "qwen2.5:3b",
            models: ["qwen2.5:3b"],
          },
          groq: {
            id: "groq",
            label: "Groq Cloud",
            description: "Cloud",
            local_only: false,
            configured: true,
            requires_consent: true,
            default_model: "openai/gpt-oss-120b",
            models: ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
            verified_models: null,
            error: null,
            limits: { max_requests_per_run: 8, max_tokens_per_run: 16000 },
          },
        },
      });
    }
    if (url.endsWith("/auto-evaluate")) {
      return new Promise((_, reject) => {
        init?.signal?.addEventListener("abort", () =>
          reject(new DOMException("Aborted", "AbortError")),
        );
      });
    }
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetchMock);

  render(
    <Workspace
      page="Smart Workspace"
      project={{ _id: "project", name: "Project" }}
      email="test@example.org"
    />,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Groq Cloud" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Question" }), {
    target: { value: "Summarize the policy" },
  });
  fireEvent.click(screen.getByText("Auto Evaluate (Dense · BM25 · Hybrid)"));
  expect(
    await screen.findByText(/Confirm explicit cloud-processing consent/i),
  ).toBeTruthy();

  fireEvent.click(
    screen.getByLabelText(/I consent to sending selected excerpts/i),
  );
  fireEvent.click(screen.getByText("Auto Evaluate (Dense · BM25 · Hybrid)"));
  const cancelBtn = await screen.findByRole("button", { name: "Cancel" });
  fireEvent.click(cancelBtn);
  expect(await screen.findByText("Evaluation cancelled.")).toBeTruthy();
});
