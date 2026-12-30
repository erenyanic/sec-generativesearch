import type { NextConfig } from "next";

// `next dev` alone: nothing but this server sits in front of the backend there.
const IS_DEVELOPMENT = process.env.NODE_ENV === "development";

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
  // In an installation nginx sends `/api/` to the backend and this server only
  // serves pages (D31). `next dev` has no nginx in front, so it forwards the calls
  // itself. Never in a build: there the backend must see the caller's address.
  rewrites: () => {
    if (!IS_DEVELOPMENT) {
      return Promise.resolve([]);
    }
    const backend = process.env.SEC_API_BASE_URL ?? "http://127.0.0.1:8000";
    return Promise.resolve([
      // The backend tells `/api/filings/` from `/api/filings`, so the slash stays.
      { source: "/api/:path*/", destination: `${backend}/api/:path*/` },
      { source: "/api/:path*", destination: `${backend}/api/:path*` },
    ]);
  },
  skipTrailingSlashRedirect: IS_DEVELOPMENT,
  // Compressing would hold a streamed answer back until it is complete.
  compress: !IS_DEVELOPMENT,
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
