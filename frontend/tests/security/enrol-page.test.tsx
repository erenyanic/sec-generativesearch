// Enrolment page.
//
// What this test file pins:
//
//   1. The "your password is the only key" warning renders ABOVE the
//      password field (DOM order is load-bearing — a user must read it
//      before they choose a password).
//   2. Password confirmation mismatch / too-short input is rejected
//      client-side WITHOUT a network call.
//   3. A successful enrolment calls `enrolUser(token, password)` and
//      the PASSWORD never appears in the captured `enrolUserRequest`
//      payload.
//   4. Backend envelopes (401 token invalid, 409 already enrolled)
//      surface verbatim without echoing the token / password.
//   5. A missing token short-circuits with an explanatory error.

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import EnrolPage from "@/app/enrol/page";
import * as apiModule from "@/lib/api";

const originalFetch = globalThis.fetch;
let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  window.location.hash = "#token=valid-token";
  fetchMock = vi.fn(async () => new Response("{}", { status: 200 }));
  globalThis.fetch = fetchMock as unknown as typeof fetch;
});

afterEach(() => {
  cleanup();
  window.location.hash = "";
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

async function renderEnrol(): Promise<void> {
  render(<EnrolPage />);
  await waitFor(() => {
    expect(screen.getByLabelText("Complete enrolment")).toBeInTheDocument();
  });
}

describe("EnrolPage — reachable by a new user", () => {
  it("[D1] shows the form without the operator screen and asks the server nothing", async () => {
    await renderEnrol();
    expect(screen.queryByLabelText("Operator sign-in")).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("[D1] ignores a token in the query string, which access logs record", async () => {
    window.location.hash = "";
    window.history.replaceState(null, "", "/enrol?token=logged-token");
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest");
    await renderEnrol();
    for (const label of ["Password", "Confirm password"]) {
      fireEvent.change(screen.getByLabelText(label), {
        target: { value: "correct-horse-battery" },
      });
    }
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    expect(await screen.findByText(/missing its token/i)).toBeInTheDocument();
    expect(enrolSpy).not.toHaveBeenCalled();
    window.history.replaceState(null, "", "/");
  });
});

describe("EnrolPage — warning placement", () => {
  it("renders the password-loss warning ABOVE the password field", async () => {
    await renderEnrol();
    const warning = screen.getByTestId("password-loss-warning");
    const passwordField = screen.getByLabelText("Password");
    // `compareDocumentPosition` returns DOCUMENT_POSITION_FOLLOWING (4)
    // when `passwordField` follows `warning` in document order.
    const position = warning.compareDocumentPosition(passwordField);
    expect(position & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("warns that the password is unrecoverable", async () => {
    await renderEnrol();
    expect(screen.getByTestId("password-loss-warning")).toHaveTextContent(
      /only key/i,
    );
  });
});

describe("EnrolPage — client-side validation", () => {
  it("rejects a password shorter than the minimum without a network call", async () => {
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest");
    await renderEnrol();
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "short" },
    });
    fireEvent.change(screen.getByLabelText("Confirm password"), {
      target: { value: "short" },
    });
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    await waitFor(() => {
      expect(screen.getByText(/must be at least 15 characters/i)).toBeInTheDocument();
    });
    expect(enrolSpy).not.toHaveBeenCalled();
  });

  it.each([
    ["one character short", "fourteen-chars", /must be at least 15 characters/i],
    ["a well-known password", "PasswordPassword", /too common/i],
    ["the username from the link", "Newcomer-newcomer-1", /your username/i],
  ])("[D11] rejects %s without a network call", async (_name, password, message) => {
    const payload = btoa("newcomer@example.com|user|1900000000|nonce");
    window.location.hash = `#token=v2.${payload}.signature`;
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest");
    await renderEnrol();
    for (const label of ["Password", "Confirm password"]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value: password } });
    }
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(enrolSpy).not.toHaveBeenCalled();
  });

  it("rejects mismatched confirmation without a network call", async () => {
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest");
    await renderEnrol();
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.change(screen.getByLabelText("Confirm password"), {
      target: { value: "correct-horse-stapler" },
    });
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    await waitFor(() => {
      expect(screen.getByText(/do not match/i)).toBeInTheDocument();
    });
    expect(enrolSpy).not.toHaveBeenCalled();
  });

  it("rejects a missing token", async () => {
    window.location.hash = "";
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest");
    await renderEnrol();
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.change(screen.getByLabelText("Confirm password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    await waitFor(() => {
      expect(screen.getByText(/missing its token/i)).toBeInTheDocument();
    });
    expect(enrolSpy).not.toHaveBeenCalled();
  });
});

// The browser derives the keys first (600,000 rounds), which can take seconds on a
// busy machine.
const SLOW = { timeout: 10_000 };

describe("EnrolPage — submission", { timeout: 20_000 }, () => {
  it("derives client-side + posts; the password never crosses the wire", async () => {
    const enrolSpy = vi
      .spyOn(apiModule, "enrolUserRequest")
      .mockResolvedValue({ enrolled: true, user_id: 9, username: "newcomer" });
    await renderEnrol();
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.change(screen.getByLabelText("Confirm password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));

    await waitFor(() => {
      expect(screen.getByLabelText("Enrolment complete")).toBeInTheDocument();
    }, SLOW);
    expect(enrolSpy).toHaveBeenCalledTimes(1);
    const sent = enrolSpy.mock.calls[0]?.[0];
    expect(sent?.token).toBe("valid-token");
    expect(sent?.kdf_algo).toBe("pbkdf2-sha256");
    expect(sent?.salt_m.length).toBe(22);
    expect(sent?.auth_proof.length).toBe(43);
    expect(sent?.locked_data_key.length).toBe(82);
    expect(JSON.stringify(enrolSpy.mock.calls)).not.toContain(
      "correct-horse-battery",
    );
  });

  it("surfaces a 409 already-enrolled envelope without echoing the token", async () => {
    vi.spyOn(apiModule, "enrolUserRequest").mockRejectedValue(
      new apiModule.ApiError(
        409,
        "enrolment_already_completed",
        "A user with this username has already enrolled.",
      ),
    );
    await renderEnrol();
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.change(screen.getByLabelText("Confirm password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    // The password-loss warning is itself role="alert", so we wait for
    // the specific error text rather than any alert node.
    const errorAlert = await screen.findByText(/already enrolled/i, undefined, SLOW);
    expect(errorAlert.textContent).not.toContain("valid-token");
  });

  it("surfaces a 401 invalid-token envelope", async () => {
    vi.spyOn(apiModule, "enrolUserRequest").mockRejectedValue(
      new apiModule.ApiError(
        401,
        "enrolment_token_invalid",
        "Enrolment token is invalid or expired.",
      ),
    );
    await renderEnrol();
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.change(screen.getByLabelText("Confirm password"), {
      target: { value: "correct-horse-battery" },
    });
    fireEvent.click(screen.getByRole("button", { name: /complete enrolment/i }));
    expect(await screen.findByText(/invalid or expired/i, undefined, SLOW)).toBeInTheDocument();
  });
});
