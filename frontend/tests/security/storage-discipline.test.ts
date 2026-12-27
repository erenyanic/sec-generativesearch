// Storage discipline.
//
// Nothing this product knows is kept in the browser, with one documented
// exception (D8): the locked copy of the vault's data key, 61 bytes of ciphertext in
// one IndexedDB record, which only `src/lib/vault-copy.ts` may touch. What it stores
// is checked in `user-vault.test.ts`. Two regression nets:
//
//   1. Static — scan every `src/` source file (excluding code comments) for any
//      way to store something in the browser.
//   2. Config — ESLint refuses the same names, with the exception for that one file.

import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { ESLint } from "eslint";
import { describe, expect, it } from "vitest";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "../..");
const srcRoot = path.resolve(repoRoot, "src");

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      out.push(...walk(full));
    } else if (/\.(ts|tsx|js|mjs)$/.test(entry)) {
      out.push(full);
    }
  }
  return out;
}

// Strip line and block comments so a "do NOT use localStorage" docstring
// does not trip the audit. Cheap regex pass is adequate; a real
// AST-based scan is overkill for a regression net.
function stripComments(src: string): string {
  let out = src.replace(/\/\*[\s\S]*?\*\//g, "");
  out = out.replace(/(^|[^:])\/\/.*$/gm, "$1");
  return out;
}

describe("localStorage ban", () => {
  it("no production source file references `localStorage` (provider keys live in sessionStorage)", () => {
    const offenders: string[] = [];
    for (const file of walk(srcRoot)) {
      const raw = readFileSync(file, "utf-8");
      const code = stripComments(raw);
      if (/\blocalStorage\b/.test(code)) {
        offenders.push(path.relative(repoRoot, file));
      }
    }
    expect(offenders).toEqual([]);
  });

  it("eslint.config.mjs declares no-restricted-globals against localStorage", () => {
    const cfg = readFileSync(
      path.resolve(repoRoot, "eslint.config.mjs"),
      "utf-8",
    );
    expect(cfg).toContain(`"no-restricted-globals"`);
    expect(cfg).toMatch(/BANNED_STORAGE = \[[^\]]*"localStorage"/);
  });

  it("eslint.config.mjs declares no-restricted-properties against window.localStorage", () => {
    const cfg = readFileSync(
      path.resolve(repoRoot, "eslint.config.mjs"),
      "utf-8",
    );
    expect(cfg).toContain(`"no-restricted-properties"`);
    expect(cfg).toMatch(/object:\s*"window", property/);
  });
});

describe("the one exception (D8)", () => {
  const EXCEPTION = "src/lib/vault-copy.ts";
  // Every other way to leave something behind in a browser.
  const STORES =
    /\b(indexedDB|IDBFactory|IDBDatabase|caches|CacheStorage|cookieStore|serviceWorker)\b|\.cookie\b|navigator\s*\.\s*storage|showSaveFilePicker/;

  it("[D8] only vault-copy.ts opens a browser database, and nothing uses another store", () => {
    const users = walk(srcRoot)
      .filter((file) => STORES.test(stripComments(readFileSync(file, "utf-8"))))
      .map((file) => path.relative(repoRoot, file));
    expect(users).toEqual([EXCEPTION]);
    const names = stripComments(
      readFileSync(path.resolve(repoRoot, EXCEPTION), "utf-8"),
    ).match(new RegExp(STORES, "g"));
    expect(new Set(names)).toEqual(new Set(["indexedDB", "IDBDatabase"]));
  });

  it("[D8] one database, one store, one record; only user-vault.ts uses it", () => {
    const code = stripComments(readFileSync(path.resolve(repoRoot, EXCEPTION), "utf-8"));
    expect(code.match(/\.open\(/g)).toEqual([".open("]);
    expect(code.match(/createObjectStore\(/g)).toHaveLength(1);
    expect(code.match(/store\.\w+\([^)]*\)/g)).toEqual([
      "store.put(copy, RECORD)",
      "store.get(RECORD)",
      "store.delete(RECORD)",
    ]);
    const importers = walk(srcRoot)
      .filter((file) => stripComments(readFileSync(file, "utf-8")).includes("vault-copy"))
      .map((file) => path.relative(repoRoot, file));
    expect(importers).toEqual(["src/lib/user-vault.ts"]);
  });

  it("[D8] ESLint refuses every store everywhere, IndexedDB in that file excepted", async () => {
    const eslint = new ESLint({ cwd: repoRoot });
    const refused = async (code: string, file: string): Promise<number> => {
      const [result] = await eslint.lintText(code, { filePath: path.resolve(repoRoot, file) });
      return (result?.messages ?? []).filter((m) => m.ruleId?.startsWith("no-restricted-"))
        .length;
    };
    const names = ["localStorage", "sessionStorage", "indexedDB", "caches", "cookieStore"];
    for (const name of names) {
      expect(await refused(`export const x = ${name};\n`, "src/lib/format.ts")).toBe(1);
      expect(await refused(`export const x = window.${name};\n`, "src/lib/format.ts")).toBe(1);
      expect(await refused(`export const x = ${name};\n`, EXCEPTION)).toBe(
        name === "indexedDB" ? 0 : 1,
      );
    }
  }, 60_000);
});

describe("no browser-storage seam (vault is in-memory + server)", () => {
  it("no production source file references `sessionStorage`", () => {
    const offenders: string[] = [];
    for (const file of walk(srcRoot)) {
      const raw = readFileSync(file, "utf-8");
      const code = stripComments(raw);
      if (/\bsessionStorage\b/.test(code)) {
        offenders.push(path.relative(repoRoot, file));
      }
    }
    expect(offenders).toEqual([]);
  });
});
