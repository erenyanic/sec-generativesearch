// The end-to-end smoke test on the Compose stack (D34, D129; WI-0.11).
//
// The first admin follows the link the server command printed, chooses a password,
// signs in, searches an empty store, reloads the page with the vault still open and
// signs out. It grows with the build steps: ingest at WI-4.11, live progress at
// WI-6.14. It asks no LLM question.

import { randomBytes } from "node:crypto";

import { expect, test, type Page } from "@playwright/test";

import type { SearchRequest, SearchResponse } from "@/lib/api-types";

/** Collects script errors and CSP or Trusted Types violations on *page*. */
function watch(page: Page): string[] {
  const faults: string[] = [];
  page.on("pageerror", (error) => faults.push(`page error: ${error.message}`));
  page.on("console", (message) => {
    if (/Content Security Policy|Trusted ?(Types?|HTML|Script)/i.test(message.text())) {
      faults.push(`console: ${message.text()}`);
    }
  });
  return faults;
}

/** A value `tests/e2e/stack.sh test` passes in. */
function fromStack(name: string): string {
  const value = process.env[name];
  if (value === undefined || value === "") {
    throw new Error(`${name} is not set: run this through tests/e2e/stack.sh`);
  }
  return value;
}

/** Searches from inside the page, for no page calls /api/search: same origin, through nginx. */
async function search(page: Page): Promise<{ status: number; body: unknown }> {
  const request: SearchRequest = { query: "supply chain risk factors" };
  return page.evaluate(async (body) => {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return { status: response.status, body: (await response.json()) as unknown };
  }, request);
}

test("[D34] [D28] [D8] the first admin enrols, signs in, searches, reloads and signs out", async ({
  page,
}) => {
  const faults = watch(page);
  const username = fromStack("E2E_USERNAME");
  // Random, for one run; never one of the well-known passwords the page refuses.
  const password = `e2e ${randomBytes(18).toString("base64url")}`;

  await page.goto(fromStack("E2E_ENROL_URL"));
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByLabel("Confirm password").fill(password);
  await page.getByRole("button", { name: "Complete enrolment" }).click();
  await expect(page.getByRole("heading", { name: "Enrolment complete" })).toBeVisible();

  // An account is not enough: nobody has signed in on this browser yet.
  const refused = await search(page);
  expect(refused.status).toBe(401);
  expect(refused.body).toMatchObject({ error: "session_required" });

  await page.goto("/");
  await expect(page).toHaveURL(/\/dashboard$/);

  const user = page.getByRole("form", { name: "User sign-in" });
  await expect(user).toBeVisible();
  await expect(user.getByRole("alert")).toHaveCount(0);
  await user.getByLabel("Username").fill(username);
  await user.getByLabel("Password").fill(password);
  await user.getByRole("button", { name: "Sign in" }).click();

  // The dashboard shows what the server says of this account.
  await expect(page.locator('dt:text-is("Admin tier") + dd')).toHaveText("yes");

  // A link opens a page without loading the site anew: Next.js may load the page's
  // script although the CSP asks for Trusted Types. `faults` holds any refusal.
  const loads: string[] = [];
  page.on("request", (request) => {
    if (request.isNavigationRequest()) loads.push(request.url());
  });
  for (const name of ["Filings", "Admin", "Chat"]) {
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page.getByRole("heading", { name, level: 1 })).toBeVisible();
  }
  expect(loads).toEqual([]);

  const empty: SearchResponse = { hits: [], total: 0 };
  expect(await search(page)).toEqual({ status: 200, body: empty });

  // Something in the vault that only its data key can show again. The address is
  // invented, and saving it contacts nobody: only an ingest would.
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  const identity = page.getByRole("form", { name: "EDGAR identity registration" });
  await identity.getByLabel("Full name").fill("E2E Test");
  await identity.getByLabel("Email").fill("e2e@example.com");
  await identity.getByRole("button", { name: "Save to vault" }).click();
  const saved = page.getByText("EDGAR identity saved to your vault.");
  await expect(saved).toBeVisible();

  // A reload empties the tab's memory. The vault opens again by itself, with the
  // browser's locked copy and the session's piece: no password, no sign-in (D8).
  const signIns: string[] = [];
  page.on("request", (request) => {
    if (request.url().includes("/api/auth/login")) signIns.push(request.url());
  });
  await page.reload();
  await expect(saved).toBeVisible();
  await expect(page.locator('dt:text-is("Admin tier") + dd')).toHaveText("yes");
  expect(signIns).toEqual([]);
  expect((await search(page)).status).toBe(200);

  // The sign-in form is the server's confirmation: nothing shows it before (SV-F20).
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(page.getByRole("form", { name: "User sign-in" })).toBeVisible();
  expect((await search(page)).status).toBe(401);

  expect(faults).toEqual([]);
});

for (const path of ["/dashboard", "/enrol", "/no-such-page"]) {
  test(`[D123] ${path} installs no Trusted Types default policy and breaks no CSP rule`, async ({
    page,
  }) => {
    // SV-F8: a pass-through `default` policy would turn Trusted Types off.
    const faults = watch(page);
    const response = await page.goto(path, { waitUntil: "networkidle" });
    expect(response?.headers()["content-security-policy"]).toContain(
      "require-trusted-types-for 'script'",
    );
    const policy = await page.evaluate(() => {
      const factory = (
        window as unknown as { trustedTypes?: { defaultPolicy: unknown } }
      ).trustedTypes;
      return factory === undefined ? "unsupported" : factory.defaultPolicy;
    });
    expect(policy).toBeNull();
    expect(faults).toEqual([]);
  });
}
