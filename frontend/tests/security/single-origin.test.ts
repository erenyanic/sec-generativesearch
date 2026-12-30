// The browser calls the API itself; this server only serves pages (D31, D1).

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

import { expect, it } from "vitest";

const SRC = join(__dirname, "../../src");

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? files(path) : [path];
  });
}

const SOURCES = files(SRC).filter((path) => /\.tsx?$/.test(path));

/** Files that hold *pattern*, but for the types generated from the API's schema. */
function holding(pattern: RegExp): string[] {
  return SOURCES.map((path) => [relative(SRC, path), readFileSync(path, "utf-8")] as const)
    .filter(([name, text]) => name !== "lib/api-types.ts" && pattern.test(text))
    .map(([name]) => name);
}

it("[D31] has no route handler, so nothing here can forward a request or a credential", () => {
  expect(SOURCES.length).toBeGreaterThan(40);
  expect(existsSync(join(SRC, "app/api"))).toBe(false);
  expect(SOURCES.filter((path) => /[/\\]route\.tsx?$/.test(path))).toEqual([]);
  expect(holding(/["']use server["']/)).toEqual([]);
});

it("[D1] knows no shared key and no address of the backend", () => {
  expect(holding(/x-(api|admin)-key/i)).toEqual([]);
  expect(holding(/\bAPI_(ADMIN_)?KEY\b/)).toEqual([]);
  expect(holding(/SEC_API_BASE_URL/)).toEqual([]);
});

it("[D31] calls fetch only in the API client", () => {
  expect(holding(/\bfetch\(/)).toEqual(["lib/api.ts"]);
});
