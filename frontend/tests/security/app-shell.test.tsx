// Signing out from the navigation bar (D2; WI-2.2). `sign-out.test.tsx` has the whole
// page, the gate included.

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ usePathname: () => "/dashboard" }));

const originalFetch = globalThis.fetch;
const originalLocation = window.location;
let assign: ReturnType<typeof vi.fn>;
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  assign = vi.fn();
  Object.defineProperty(window, "location", { configurable: true, value: { assign } });
  fetchMock = vi.fn(async () => new Response("{}", { status: 200 }));
  globalThis.fetch = fetchMock as unknown as typeof fetch;
});

afterEach(() => {
  cleanup();
  Object.defineProperty(window, "location", { configurable: true, value: originalLocation });
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

describe("AppShell sign-out", () => {
  it.each([
    ["Sign out", false],
    ["Sign out everywhere", true],
  ])("[D2] %s ends the session, then reloads the whole page", async (label, everywhere) => {
    // Fresh modules: a real page is gone after the first sign-out.
    vi.resetModules();
    await import("@/lib/api"); // first: `user-vault`, `api` and `provider-keys` form a ring
    const vault = await import("@/lib/user-vault");
    const { AppShell } = await import("@/components/app-shell");
    const signOut = vi.spyOn(vault, "signOutUser").mockResolvedValue(true);
    render(<AppShell>page</AppShell>);
    fireEvent.click(screen.getByRole("button", { name: label }));
    await waitFor(() => {
      expect(assign).toHaveBeenCalledWith("/");
    });
    expect(signOut).toHaveBeenCalledExactlyOnceWith(everywhere);
    // One session to end, and `signOutUser` ends it.
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
