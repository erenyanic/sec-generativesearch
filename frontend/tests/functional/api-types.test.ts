// @vitest-environment node

// The generated API types (D34, D129; WI-0.11). CI's `frontend` job runs
// `pnpm check:api-types`, which fails when `src/lib/api-types.ts` is not what
// `openapi.json` generates. These tests run that script's own command in a
// scratch directory, so a change of its flags is covered too. The other link,
// `openapi.json` against the app, is `tests/api/test_openapi_schema.py`.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

const FRONTEND = path.resolve(import.meta.dirname, "../..");
const CLI = path.join(FRONTEND, "node_modules/openapi-typescript/bin/cli.js");
const TYPES = "src/lib/api-types.ts";

const scripts = (
  JSON.parse(fs.readFileSync(path.join(FRONTEND, "package.json"), "utf8")) as {
    scripts: Record<string, string>;
  }
).scripts;

let scratch: string;

beforeEach(() => {
  scratch = fs.mkdtempSync(path.join(os.tmpdir(), "api-types-"));
  fs.mkdirSync(path.join(scratch, "src/lib"), { recursive: true });
  for (const file of ["openapi.json", TYPES]) {
    fs.copyFileSync(path.join(FRONTEND, file), path.join(scratch, file));
  }
});

afterEach(() => {
  fs.rmSync(scratch, { recursive: true, force: true });
});

function check(): number | null {
  const [program, ...flags] = (scripts["generate:api-types"] ?? "").split(" ");
  expect(program).toBe("openapi-typescript");
  return spawnSync(process.execPath, [CLI, ...flags, "--check"], {
    cwd: scratch,
  }).status;
}

describe("[D34] [D129] generated API types", () => {
  it("the check script is the generator with --check", () => {
    expect(scripts["check:api-types"]).toBe(
      "pnpm generate:api-types --check",
    );
  });

  it("match the tracked schema", () => {
    expect(check()).toBe(0);
  });

  it("are stale once a response field is renamed in the schema", () => {
    const file = path.join(scratch, "openapi.json");
    const before = fs.readFileSync(file, "utf8");
    const after = before.replaceAll('"storage_filings"', '"storage_count"');
    expect(after).not.toBe(before);
    fs.writeFileSync(file, after);
    expect(check()).toBe(1);
  });

  it("are stale once the generated file is edited by hand", () => {
    fs.appendFileSync(path.join(scratch, TYPES), "export type Extra = string;\n");
    expect(check()).toBe(1);
  });
});
