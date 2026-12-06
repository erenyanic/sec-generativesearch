// Trusted Types lock (SV-F8).
//
// The CSP sends `require-trusted-types-for 'script'` (csp.test.ts), so a
// string reaching a DOM sink is refused. The root layout used to queue a
// pass-through `default` policy (`createHTML: (s) => s`, …) through
// `next/script`. Next's runtime injected it via `innerHTML`, itself a sink,
// so the browser refused it and the policy never installed. Had it ever
// installed, Trusted Types would have become a no-op on every page.
// Verified in Chromium on the standalone build (2026-12-06, Next 16.4.6):
// every page hydrates with `trustedTypes.defaultPolicy === null` and no
// Trusted Types or CSP violation. These checks keep the policy gone and the
// pages dynamic, so Next keeps stamping the per-request nonce.

import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "../..");
const srcRoot = path.resolve(repoRoot, "src");

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    if (statSync(full).isDirectory()) {
      out.push(...walk(full));
    } else if (/\.(ts|tsx|js|jsx|mjs)$/.test(entry)) {
      out.push(full);
    }
  }
  return out;
}

function sources(): { file: string; text: string }[] {
  return [...walk(srcRoot), path.join(repoRoot, "middleware.ts")].map((file) => ({
    file: path.relative(repoRoot, file),
    text: readFileSync(file, "utf-8"),
  }));
}

describe("Trusted Types: no default policy", () => {
  it("[D123] no source creates a Trusted Types policy named default", () => {
    const re = /createPolicy\(\s*["'`]default["'`]/;
    expect(sources().filter((s) => re.test(s.text)).map((s) => s.file)).toEqual([]);
  });

  it("[D123] no source installs a policy through a beforeInteractive script", () => {
    const offenders = sources()
      .filter(
        (s) =>
          /trusted-types-default-policy/.test(s.text) ||
          /strategy=["']beforeInteractive["']/.test(s.text),
      )
      .map((s) => s.file);
    expect(offenders).toEqual([]);
  });

  it("[D123] the root layout reads the request headers, keeping pages dynamic for the nonce", () => {
    const layout = readFileSync(path.join(srcRoot, "app", "layout.tsx"), "utf-8");
    expect(layout).toMatch(/await headers\(\)/);
  });
});
