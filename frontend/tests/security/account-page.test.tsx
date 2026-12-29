// Changing one's own password (D11, D2; WI-2.8). The cryptography of it is in
// `user-vault.test.ts`.

import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import AccountPage from "@/app/(app)/account/page";
import { loginUser, resetLocalState } from "@/lib/user-vault";
import { FakeBackend, installIndexedDb, makeAccount } from "./_vault-harness";

const OLD = "seven quiet grey harbours"; // pragma: allowlist secret
const NEW = "nine loud orange mountains"; // pragma: allowlist secret

let backend: FakeBackend;

beforeEach(async () => {
  installIndexedDb();
  backend = new FakeBackend();
  backend.add(await makeAccount(OLD));
  await loginUser("pat", OLD);
  backend.sent.length = 0;
  render(<AccountPage />);
});

afterEach(() => {
  cleanup();
  resetLocalState();
  vi.unstubAllGlobals();
});

const fields = (): HTMLInputElement[] =>
  ["Current password", "New password", "Confirm new password"].map((name) =>
    screen.getByLabelText<HTMLInputElement>(name),
  );

async function submit(...values: string[]): Promise<void> {
  const user = userEvent.setup();
  for (const [i, field] of fields().entries()) {
    await user.clear(field);
    await user.type(field, values[i]!);
  }
  await user.click(screen.getByRole("button", { name: "Change password" }));
}

describe("changing the password", () => {
  it("[D11] changes it, empties the fields and sends no password", async () => {
    await submit(OLD, NEW, NEW);
    expect(
      await screen.findByText(/changed. Every other browser is signed out/, undefined, {
        timeout: 10_000,
      }),
    ).toBeInTheDocument();
    expect(fields().map((f) => f.value)).toEqual(["", "", ""]);
    expect(fields().map((f) => f.type)).toEqual(["password", "password", "password"]);
    expect(JSON.stringify(backend.sent)).not.toMatch(/harbours|mountains/);
    resetLocalState();
    await expect(loginUser("pat", OLD)).rejects.toMatchObject({ code: "login_refused" });
    await loginUser("pat", NEW);
  }, 20_000);

  it("[D11] says so when the current password is wrong, and changes nothing", async () => {
    await submit("some other password", NEW, NEW);
    const alert = await screen.findByRole("alert", undefined, { timeout: 10_000 });
    expect(alert).toHaveTextContent(/^Your password was not changed/);
    expect(fields().map((f) => f.value)).toEqual(["", "", ""]);
    resetLocalState();
    await loginUser("pat", OLD);
  }, 20_000);

  it.each([
    ["too short", [OLD, "short", "short"], /at least 15 characters/],
    ["another confirmation", [OLD, NEW, `${NEW}x`], /do not match/],
    ["the same again", [OLD, OLD, OLD], /same as the current one/],
  ])("[D11] refuses %s before anything is sent", async (_, values, message) => {
    await submit(...values);
    expect(screen.getByRole("alert")).toHaveTextContent(message);
    expect(backend.sent).toEqual([]);
  });
});
