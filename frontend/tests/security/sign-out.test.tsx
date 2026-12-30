// Signing out on the page as it is: the shell inside the gate (D130; SV-F20).
//
// Signing out locks the vault before it asks the server, and a locked vault makes the
// gate take the shell away. What the shell wanted to say after a failure was therefore
// never on the page: a sign-in form was, although the session was still open.

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("next/navigation", () => ({ usePathname: () => "/dashboard" }));

import * as apiModule from "@/lib/api";

import { AppShell } from "@/components/app-shell";
import { LoginGate } from "@/components/login-gate";
import { isUnlocked, loginUser, resetLocalState } from "@/lib/user-vault";
import { makeAccount } from "./_vault-harness";

const originalLocation = window.location;
let assign: ReturnType<typeof vi.fn>;

beforeEach(async () => {
  assign = vi.fn();
  Object.defineProperty(window, "location", { configurable: true, value: { assign } });
  const account = await makeAccount("pw");
  vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue(account.params);
  vi.spyOn(apiModule, "loginRequest").mockResolvedValue(account.login);
  await loginUser("pat", "pw");
  render(
    <LoginGate>
      <AppShell>page</AppShell>
    </LoginGate>,
  );
});

afterEach(() => {
  cleanup();
  resetLocalState();
  Object.defineProperty(window, "location", { configurable: true, value: originalLocation });
  vi.restoreAllMocks();
});

const outage = new apiModule.ApiError(503, "database_unavailable", "x");

describe("signing out", () => {
  it("[D130] shows no sign-in form until the server has confirmed it", async () => {
    let confirm: (answer: { cleared: boolean }) => void = () => undefined;
    vi.spyOn(apiModule, "signOutRequest").mockReturnValue(
      new Promise((resolve) => {
        confirm = resolve;
      }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }));
    expect(await screen.findByText("Signing out…")).toBeInTheDocument();
    expect(isUnlocked()).toBe(false);
    expect(screen.queryByText("page")).toBeNull();
    expect(screen.queryByRole("form", { name: "User sign-in" })).toBeNull();
    expect(assign).not.toHaveBeenCalled();
    confirm({ cleared: true });
    await waitFor(() => {
      expect(assign).toHaveBeenCalledWith("/");
    });
    // The page load that follows shows the form; this page never does.
    expect(screen.queryByRole("form", { name: "User sign-in" })).toBeNull();
  });

  it.each([
    ["Sign out", "signOutRequest"],
    ["Sign out everywhere", "signOutEverywhereRequest"],
  ] as const)("[D130] %s says when it failed, and tries the same again", async (label, request) => {
    const asked = vi.spyOn(apiModule, request).mockRejectedValueOnce(outage);
    asked.mockResolvedValueOnce({ cleared: true, ended: 2 } as never);
    fireEvent.click(await screen.findByRole("button", { name: label }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/still be signed in/i);
    expect(screen.queryByRole("form", { name: "User sign-in" })).toBeNull();
    expect(isUnlocked()).toBe(false);
    expect(assign).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => {
      expect(assign).toHaveBeenCalledWith("/");
    });
    expect(asked).toHaveBeenCalledTimes(2);
  });
});
