// `next dev` forwards the API calls itself; a build never does (nginx does, D31).

import { afterEach, expect, it, vi } from "vitest";

async function configFor(mode: "development" | "production") {
  vi.resetModules();
  vi.stubEnv("NODE_ENV", mode);
  vi.stubEnv("SEC_API_BASE_URL", "http://backend:8000");
  return (await import("../../next.config")).default;
}

afterEach(() => {
  vi.unstubAllEnvs();
});

it("[D31] forwards the API in development only, and keeps a trailing slash", async () => {
  const development = await configFor("development");
  expect(await development.rewrites?.()).toEqual([
    { source: "/api/:path*/", destination: "http://backend:8000/api/:path*/" },
    { source: "/api/:path*", destination: "http://backend:8000/api/:path*" },
  ]);
  expect(development.skipTrailingSlashRedirect).toBe(true);

  const production = await configFor("production");
  expect(await production.rewrites?.()).toEqual([]);
  expect(production.skipTrailingSlashRedirect).toBe(false);
  expect(production.compress).toBe(true);
});
