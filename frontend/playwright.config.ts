import { defineConfig, devices } from "@playwright/test";

// The end-to-end test (D34, D129). It runs against the Compose stack that
// `tests/e2e/stack.sh` starts, in the Playwright image that script pins.
export default defineConfig({
  testDir: "./tests/e2e",
  outputDir: "/tmp/playwright-results",
  forbidOnly: true,
  // A pass on a second try would hide a fault.
  retries: 0,
  workers: 1,
  // The first search loads the embedding model on a CPU.
  timeout: 180_000,
  expect: { timeout: 15_000 },
  reporter: "list",
  use: {
    ...devices["Desktop Chrome"],
    baseURL: process.env.E2E_BASE_URL ?? "https://localhost:8443",
    // The stack's certificate is a throwaway one, made for this run.
    ignoreHTTPSErrors: true,
  },
});
