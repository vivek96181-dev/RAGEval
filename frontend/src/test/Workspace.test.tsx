// @vitest-environment jsdom
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { it, vi, expect, afterEach } from "vitest";
import { App } from "../App";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
it("displays a real API error in the playground", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(
        Response.json({ ready: true, mongodb: true, ai: true }),
      )
      .mockResolvedValueOnce(
        Response.json({ error: "No corpus" }, { status: 400 }),
      ),
  );
  render(<App />);
  fireEvent.click(screen.getByText("Playground"));
  fireEvent.change(screen.getByLabelText("Question"), {
    target: { value: "where" },
  });
  fireEvent.click(screen.getByText("Run query"));
  expect(await screen.findByText("No corpus")).toBeTruthy();
});
it("lists documents via Express", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(
        Response.json({ ready: true, mongodb: true, ai: true }),
      )
      .mockResolvedValueOnce(
        Response.json([{ _id: "id", name: "file.txt", characters: 20 }]),
      ),
  );
  render(<App />);
  fireEvent.click(screen.getByText("Documents"));
  expect(await screen.findByText(/file.txt/)).toBeTruthy();
});
