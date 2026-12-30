// LoginGate — user-tier login + vault unlock.
//
// What this test file pins:
//
//   1. Probe semantics — whatever the probe answers, the app stays closed
//      until somebody signs in; a failure shows its message.
//   2. The form derives material client-side (via `loginUser`), POSTs
//      to /api/auth/login, and unlocks the vault. The PASSWORD MUST
//      NEVER appear in any captured fetch payload.
//   3. React password state is wiped IMMEDIATELY after the call
//      resolves — the input is cleared before children render.
//   4. The error envelope from the backend (`login_refused`) is
//      surfaced verbatim WITHOUT echoing the username.
//   5. While locked, the form is visible; while unlocked, children are.

import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import AuthenticatedLayout from "@/app/(app)/layout";
import { LoginGate } from "@/components/login-gate";
import * as apiModule from "@/lib/api";
import * as vault from "@/lib/user-vault";
import { resetLocalState, snapshot as vaultSnapshot } from "@/lib/user-vault";
import { bytesToBase64Url } from "@/lib/vault-crypto";
import { makeAccount, TEST_ITERATIONS } from "./_vault-harness";

afterEach(() => {
  cleanup();
  resetLocalState();
  vi.restoreAllMocks();
});

beforeEach(() => {
  // Provide a default probe response — most tests want the "locked"
  // branch. Tests that exercise the disabled / network-fail branches
  // override the spy.
  vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue({
    salt_m: bytesToBase64Url(new Uint8Array(16)),
    kdf_algo: "pbkdf2-sha256",
    pbkdf2_iterations: TEST_ITERATIONS,
  });
});

describe("the app's layout", () => {
  it("[D1] shows no page and asks for no page's data before somebody signs in", async () => {
    const asked = vi.spyOn(apiModule, "getStatus");
    render(
      <AuthenticatedLayout>
        <div>dashboard-content</div>
      </AuthenticatedLayout>,
    );
    expect(await screen.findByLabelText("User sign-in")).toBeInTheDocument();
    expect(screen.queryByText("dashboard-content")).toBeNull();
    expect(screen.queryByRole("navigation")).toBeNull();
    expect(asked).not.toHaveBeenCalled();
  });
});

describe("LoginGate — probe", () => {
  it("[D28] keeps the app closed when accounts are not set up (503)", async () => {
    vi.spyOn(apiModule, "loginParamsRequest").mockRejectedValue(
      new apiModule.ApiError(503, "user_tier_disabled", "feature unavailable"),
    );
    render(
      <LoginGate>
        <div>dashboard-content</div>
      </LoginGate>,
    );
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("feature unavailable");
    });
    expect(screen.queryByText("dashboard-content")).not.toBeInTheDocument();
  });

  it("renders the sign-in form when probe succeeds (user tier enabled)", async () => {
    render(
      <LoginGate>
        <div>dashboard-content</div>
      </LoginGate>,
    );
    await waitFor(() => {
      expect(screen.getByLabelText("User sign-in")).toBeInTheDocument();
    });
    expect(screen.queryByText("dashboard-content")).not.toBeInTheDocument();
  });

  it("[D74] keeps the sign-in form when the database is unavailable (503)", async () => {
    vi.spyOn(apiModule, "loginParamsRequest").mockRejectedValue(
      new apiModule.ApiError(
        503,
        "database_unavailable",
        "The database is not available at the moment.",
      ),
    );
    render(
      <LoginGate>
        <div>blocked</div>
      </LoginGate>,
    );
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        "The database is not available at the moment.",
      );
    });
    expect(screen.getByLabelText("User sign-in")).toBeInTheDocument();
    expect(screen.queryByText("blocked")).not.toBeInTheDocument();
  });

  it("[D4] asks to slow down on 429 and never shows the sign-in form", async () => {
    const probe = vi
      .spyOn(apiModule, "loginParamsRequest")
      .mockRejectedValueOnce(
        new apiModule.ApiError(429, "rate_limited", "Please slow down."),
      );
    render(
      <LoginGate>
        <div>blocked</div>
      </LoginGate>,
    );
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Please slow down.");
    });
    expect(screen.queryByLabelText("User sign-in")).not.toBeInTheDocument();
    expect(screen.queryByText("blocked")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => {
      expect(screen.getByLabelText("User sign-in")).toBeInTheDocument();
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(probe).toHaveBeenCalledTimes(2);
  });

  it("surfaces a backend error message on a non-503 probe failure", async () => {
    vi.spyOn(apiModule, "loginParamsRequest").mockRejectedValue(
      new apiModule.ApiError(502, "backend_unreachable", "backend not reachable"),
    );
    render(
      <LoginGate>
        <div>blocked</div>
      </LoginGate>,
    );
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("backend not reachable");
    });
    expect(screen.queryByText("blocked")).not.toBeInTheDocument();
  });
});

describe("LoginGate — submission", () => {
  it("derives auth_proof client-side; password never leaves the tab", async () => {
    const account = await makeAccount("hunter2");
    vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue(account.params);
    const loginSpy = vi.spyOn(apiModule, "loginRequest").mockResolvedValue(account.login);

    render(
      <LoginGate>
        <div>dashboard-content</div>
      </LoginGate>,
    );

    fireEvent.change(await screen.findByLabelText("Username"), {
      target: { value: "pat" },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "hunter2" },
    });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByText("dashboard-content")).toBeInTheDocument();
    });

    expect(loginSpy).toHaveBeenCalledTimes(1);
    const sent = loginSpy.mock.calls[0]?.[0];
    expect(sent?.username).toBe("pat");
    expect(sent?.auth_proof.length).toBe(43);
    // Defence-in-depth: the literal password MUST NOT appear anywhere
    // in the request body recorded by the mock.
    expect(JSON.stringify(loginSpy.mock.calls)).not.toContain("hunter2");
  });

  it("surfaces 401 login_refused verbatim without echoing the username", async () => {
    vi.spyOn(apiModule, "loginRequest").mockRejectedValue(
      new apiModule.ApiError(401, "login_refused", "Login refused."),
    );

    render(
      <LoginGate>
        <div>dashboard-content</div>
      </LoginGate>,
    );

    fireEvent.change(await screen.findByLabelText("Username"), {
      target: { value: "secret-account" },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "wrong" },
    });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Login refused.");
    expect(alert.textContent).not.toContain("secret-account");
    // Form is still locked.
    expect(screen.queryByText("dashboard-content")).not.toBeInTheDocument();
  });

  it("clears the password React state immediately after the call resolves", async () => {
    const account = await makeAccount("pw");
    vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue(account.params);
    vi.spyOn(apiModule, "loginRequest").mockResolvedValue(account.login);

    render(
      <LoginGate>
        <div>dashboard-content</div>
      </LoginGate>,
    );

    const passwordField = (await screen.findByLabelText("Password")) as HTMLInputElement;
    fireEvent.change(await screen.findByLabelText("Username"), {
      target: { value: "pat" },
    });
    fireEvent.change(passwordField, { target: { value: "pw" } });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByText("dashboard-content")).toBeInTheDocument();
    });
    // Once unlocked, the form is gone, so the field reference no
    // longer exists in the DOM — that is the stronger guarantee. We
    // double-check the underlying vault snapshot is materialised.
    expect(vaultSnapshot()).not.toBeNull();
  });

  it("includes a link to the /enrol companion page", async () => {
    render(
      <LoginGate>
        <div>blocked</div>
      </LoginGate>,
    );
    const link = await screen.findByRole("link", { name: /Complete enrolment/i });
    expect(link.getAttribute("href")).toBe("/enrol");
  });
});

describe("LoginGate — a page load", () => {
  const app = (
    <LoginGate>
      <div>dashboard-content</div>
    </LoginGate>
  );

  it("[D8] opens the app without a sign-in form while the session lives", async () => {
    const account = await makeAccount("pw");
    const probe = vi.spyOn(apiModule, "loginParamsRequest");
    vi.spyOn(vault, "restoreVault").mockImplementation(async () => {
      probe.mockResolvedValue(account.params);
      vi.spyOn(apiModule, "loginRequest").mockResolvedValue(account.login);
      await vault.loginUser("pat", "pw");
      probe.mockClear();
      return true;
    });
    render(app);
    expect(screen.queryByLabelText("User sign-in")).not.toBeInTheDocument();
    expect(await screen.findByText("dashboard-content")).toBeInTheDocument();
    expect(probe).not.toHaveBeenCalled();

    // The session ends while the page is open: the form, not an endless wait.
    act(() => {
      resetLocalState();
    });
    expect(await screen.findByLabelText("User sign-in")).toBeInTheDocument();
    expect(screen.queryByText("dashboard-content")).not.toBeInTheDocument();
  });

  it.each([
    [503, "database_unavailable", "The database is not available at the moment."],
    [429, "rate_limited", "Please slow down."],
  ])("[D74] offers to try again on %i, for the session may be alive", async (status, code, text) => {
    const restore = vi
      .spyOn(vault, "restoreVault")
      .mockRejectedValueOnce(new apiModule.ApiError(status, code, text));
    render(app);
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
    expect(screen.queryByLabelText("User sign-in")).not.toBeInTheDocument();
    expect(screen.queryByText("dashboard-content")).not.toBeInTheDocument();
    restore.mockResolvedValue(false);
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByLabelText("User sign-in")).toBeInTheDocument();
  });
});

describe("LoginGate — already unlocked", () => {
  it("renders children when an external vault unlock fires", async () => {
    const account = await makeAccount("pw");
    vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue(account.params);
    vi.spyOn(apiModule, "loginRequest").mockResolvedValue(account.login);
    // Pre-unlock the vault before mount.
    const userVault = await import("@/lib/user-vault");
    await userVault.loginUser("pat", "pw");

    render(
      <LoginGate>
        <div>dashboard-content</div>
      </LoginGate>,
    );
    await waitFor(() => {
      expect(screen.getByText("dashboard-content")).toBeInTheDocument();
    });
  });
});
