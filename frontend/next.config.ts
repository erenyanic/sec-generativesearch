import type { NextConfig } from "next";

import { buildBackendUrl } from "./src/lib/backend";

// Per-request CSP nonces live in src/middleware.ts, not here — config-level
// `headers()` cannot mint a per-request value. Static security headers that
// never need a nonce are still set in middleware too, so the whole header
// surface stays in one auditable place.
//
// The build uses webpack, not Turbopack, Next's default. To open a page from a link,
// Next loads that page's script; Turbopack's loader sets its address as a plain string,
// which our Trusted Types rule refuses, so every such click reloaded the whole page.
// webpack's loader has a named policy, `nextjs`. Seen in Next 16.4.6 and 16.5.3. When a
// release fixes Turbopack, drop `--webpack` from `pnpm build`: the end-to-end test
// (`tests/e2e/smoke.spec.ts`) says whether it did.
const config: NextConfig = {
  // Enrolment calls the backend directly. In an installation nginx routes
  // `/api/` to it; `next dev` has no nginx in front, so it forwards this one
  // path. Never in a build: there the backend must see the caller's address.
  rewrites: () =>
    Promise.resolve(
      process.env.NODE_ENV === "development"
        ? [
            {
              source: "/api/auth/enrol",
              destination: buildBackendUrl("/api/auth/enrol"),
            },
          ]
        : [],
    ),
  // The proxy under `/api/admin/` keeps a trailing slash (LR361). Next would
  // redirect it away first, and the backend then sent the browser to its own
  // internal address: the dashboard, filings and providers pages stayed empty.
  // Goes with the proxy at WI-2.9.
  skipTrailingSlashRedirect: true,
  reactStrictMode: true,
  poweredByHeader: false,
  productionBrowserSourceMaps: false,
  // Self-contained server bundle for the container image. Next traces the
  // minimal runtime dependency set into `.next/standalone/`, so the runtime
  // image copies that tree + `.next/static` and runs `node server.js` with NO
  // `node_modules` install and NO pnpm at runtime. The standalone server is
  // produced by `next build --webpack`, so the compiled middleware (and its
  // per-request CSP headers) ships correctly — unlike `next dev`.
  output: "standalone",
  // The SPA renders no `next/image`, so the `/_next/image` optimizer has no
  // caller — yet left enabled it is a live, unauthenticated route that feeds
  // fetched bytes to sharp → libvips / libheif (the GHSA-2xp9-vwfh-vxw4 decode
  // path). `unoptimized` unregisters the route (404). Locked by
  // tests/security/image-optimizer.test.ts together with a no-`next/image` scan.
  images: { unoptimized: true },
  // With the optimizer off nothing loads sharp, yet Next still traced it and
  // its native libvips into `.next/standalone/` (SV-F1 residual). Keep the
  // unreachable native code out of the runtime image. Locked by
  // tests/security/image-optimizer.test.ts.
  outputFileTracingExcludes: {
    "*": [
      "node_modules/sharp/**",
      "node_modules/@img/**",
      "node_modules/.pnpm/sharp@*/**",
      "node_modules/.pnpm/@img+sharp-*/**",
      "node_modules/.pnpm/node_modules/sharp/**",
      "node_modules/.pnpm/node_modules/@img/**",
    ],
  },
};

export default config;
