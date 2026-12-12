// The end-to-end smoke test on the Compose stack (D34, D129; WI-0.11).
//
// Step 0: open the app, pass WelcomeGate, run one search on an empty store. It
// grows with the build steps: sign-in and sign-out at WI-2.11, ingest at
// WI-4.11, live progress at WI-6.14. It asks no LLM question.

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

test("[D34] [D129] opens the app, passes WelcomeGate and searches an empty store", async ({
  page,
}) => {
  const faults = watch(page);
  await page.goto("/");
  await expect(page).toHaveURL(/\/dashboard$/);

  // Compose sets no API_KEY, so any two non-empty values pass the gate; it
  // still insists on both. WI-2.9 removes it.
  const operator = page.getByRole("form", { name: "Operator sign-in" });
  await operator.getByLabel("API key").fill("e2e-no-key-is-set");
  await operator.getByLabel("Admin key").fill("e2e-no-key-is-set");
  await operator.getByRole("button", { name: "Sign in" }).click();

  // Compose's two secret files turn the user tier on, so the user sign-in is
  // next. The form also renders when the API cannot be reached, with an alert
  // in it, so its absence shows that the API answered through the proxy.
  // Nobody is enrolled; signing in joins at WI-2.11.
  const user = page.getByRole("form", { name: "User sign-in" });
  await expect(user).toBeVisible();
  await expect(user.getByRole("alert")).toHaveCount(0);

  // No page calls /api/search, so the browser does: same origin, through nginx.
  const request: SearchRequest = { query: "supply chain risk factors" };
  const answer = await page.evaluate(async (body) => {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return { status: response.status, body: (await response.json()) as unknown };
  }, request);
  const empty: SearchResponse = { hits: [], total: 0 };
  expect(answer).toEqual({ status: 200, body: empty });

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
