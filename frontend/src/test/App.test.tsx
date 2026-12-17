// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { it, afterEach, expect, vi } from "vitest";
import { Dashboard } from "../pages/Dashboard";
const fetchMock = vi.fn();
function mount(): void {
  vi.stubGlobal("fetch", fetchMock);
  render(<Dashboard />);
}
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  fetchMock.mockReset();
});
function healthy(): Response {
  return Response.json({ ready: true, mongodb: true, ai: true });
}
it("loads and cancels", () => {
  fetchMock.mockReturnValue(new Promise(() => {}));
  mount();
  expect(screen.getAllByText(/Checking/)).toHaveLength(3);
  cleanup();
  expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
});
it("shows healthy services", async () => {
  fetchMock.mockResolvedValue(healthy());
  mount();
  expect(await screen.findAllByText(/Connected/)).toHaveLength(3);
});
it("handles partial failure", async () => {
  fetchMock.mockResolvedValue(
    Response.json({ ready: false, mongodb: true, ai: false }, { status: 503 }),
  );
  mount();
  await screen.findByText(/Unavailable/);
  expect(screen.getAllByText(/Connected/)).toHaveLength(2);
});
it("handles connection failure", async () => {
  fetchMock.mockRejectedValue(Error());
  mount();
  await screen.findByText(/Unavailable/);
  expect(screen.getAllByText(/Unknown/)).toHaveLength(2);
});
it("rejects malformed payload", async () => {
  fetchMock.mockResolvedValue(Response.json({}));
  mount();
  await screen.findByText(/Invalid response/);
});
it("recovers manually", async () => {
  fetchMock.mockRejectedValueOnce(Error()).mockResolvedValueOnce(healthy());
  mount();
  await screen.findByText(/Unavailable/);
  fireEvent.click(screen.getByRole("button"));
  expect(await screen.findAllByText(/Connected/)).toHaveLength(3);
});
