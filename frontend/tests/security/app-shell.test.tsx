// Signing out from the navigation bar (D2, D130; WI-2.2).

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ usePathname: () => "/dashboard" }));

// `api` first: `user-vault`, `api` and `provider-keys` import each other.
import "@/lib/api";

import { AppShell } from "@/components/app-shell";
import * as vault from "@/lib/user-vault";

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
    const signOut = vi.spyOn(vault, "signOutUser").mockResolvedValue(true);
    render(<AppShell>page</AppShell>);
    fireEvent.click(screen.getByRole("button", { name: label }));
    await waitFor(() => {
      expect(assign).toHaveBeenCalledWith("/");
    });
    expect(signOut).toHaveBeenCalledWith(everywhere);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("[D130] says so when the server did not confirm, and lets the person retry", async () => {
    // Without a time limit the session stays open; a sign-in form would hide that.
    vi.spyOn(vault, "signOutUser").mockResolvedValueOnce(false).mockResolvedValueOnce(true);
    render(<AppShell>page</AppShell>);
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/still be signed in/i);
    expect(assign).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await waitFor(() => {
      expect(assign).toHaveBeenCalledWith("/");
    });
  });
});
