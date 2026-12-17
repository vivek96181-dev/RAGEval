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
