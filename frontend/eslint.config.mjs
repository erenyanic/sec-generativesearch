// Flat-config consumer for ESLint 9 + Next.js 16. `eslint-config-next`
// already exports a flat-config array, so we spread it directly — the
// older `FlatCompat`/`extends` bridge tripped a circular-ref validation
// bug under the new Next config shape.

import nextConfig from "eslint-config-next";
import nextCoreWebVitals from "eslint-config-next/core-web-vitals";

const BANNED_STORAGE = ["localStorage", "sessionStorage", "indexedDB", "caches", "cookieStore"];
const message =
  "Nothing is stored in the browser, except the locked key in src/lib/vault-copy.ts (D8).";
const asGlobal = (name) => ({ name, message });
const asProperties = (property) => [
  { object: "window", property, message },
  { object: "globalThis", property, message },
  { object: "self", property, message },
];

const config = [
  ...nextConfig,
  ...nextCoreWebVitals,
  {
    // XSS-hygiene lock-in. These rules ship from day one so an injected
    // script cannot ride on a forgotten `dangerouslySetInnerHTML` or a
    // stray `eval`. Update `tests/security/eslint-rules.test.ts` in
    // lockstep with any change here — the regression test asserts the rule
    // set is present.
    rules: {
      "react/no-danger": "error",
      "react/jsx-no-script-url": "error",
      "react/jsx-no-target-blank": [
        "error",
        { allowReferrer: false, enforceDynamicLinks: "always" },
      ],
      "no-eval": "error",
      "no-implied-eval": "error",
      "no-new-func": "error",
      "no-script-url": "error",
      // Nothing is kept in the browser's storage (D8). The one exception is
      // the locked copy of the vault's data key in `src/lib/vault-copy.ts`,
      // below. Update the storage-discipline test together with any change.
      "no-restricted-globals": ["error", ...BANNED_STORAGE.map(asGlobal)],
      "no-restricted-properties": ["error", ...BANNED_STORAGE.flatMap(asProperties)],
    },
  },
  {
    // The one documented exception (D8): this file may open IndexedDB, and still
    // nothing else.
    files: ["src/lib/vault-copy.ts"],
    rules: {
      "no-restricted-globals": [
        "error",
        ...BANNED_STORAGE.filter((name) => name !== "indexedDB").map(asGlobal),
      ],
    },
  },
  {
    // Tests load DOM globals via happy-dom and may use deliberate-XSS
    // fixtures to assert the sanitiser. The lint rules stay strict
    // outside this folder.
    files: ["tests/**/*.{ts,tsx}"],
    rules: {
      "react/no-danger": "off",
      // Tests may reference `localStorage` to assert it is NOT being
      // written; the runtime ban stays in effect for production source.
      "no-restricted-globals": "off",
      "no-restricted-properties": "off",
    },
  },
  {
    ignores: [".next/**", "node_modules/**", "out/**", "coverage/**"],
  },
];

export default config;
