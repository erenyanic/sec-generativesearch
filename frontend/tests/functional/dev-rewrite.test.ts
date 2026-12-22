// The one rewrite in next.config.ts: enrolment without nginx, in `next dev` only.

import { afterEach, expect, it, vi } from "vitest";

import config from "../../next.config";

afterEach(() => {
  vi.unstubAllEnvs();
});

it("[D1] forwards only the enrolment path, and only in development", async () => {
  vi.stubEnv("SEC_API_BASE_URL", "http://backend:8000");
  vi.stubEnv("NODE_ENV", "development");
  expect(await config.rewrites?.()).toEqual([
    {
      source: "/api/auth/enrol",
      destination: "http://backend:8000/api/auth/enrol",
    },
  ]);
  vi.stubEnv("NODE_ENV", "production");
  expect(await config.rewrites?.()).toEqual([]);
});
