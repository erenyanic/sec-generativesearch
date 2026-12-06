import type { Metadata } from "next";
import { headers } from "next/headers";
import type { JSX, ReactNode } from "react";

import "./globals.css";

export const metadata: Metadata = {
  title: "SEC-GenerativeSearch",
  description:
    "Security-first RAG system for SEC filings with grounded answers and citations.",
  robots: {
    index: false,
    follow: false,
  },
};

// No Trusted Types `default` policy (SV-F8). The CSP keeps
// `require-trusted-types-for 'script'` (src/lib/security-headers.ts), so a
// string reaching a DOM sink is refused outright. A pass-through default
// policy would turn that enforcement into a no-op; nothing here needs one.
// Locked by tests/security/trusted-types.test.ts.

export default async function RootLayout({
  children,
}: {
  children: ReactNode;
}): Promise<JSX.Element> {
  // Reading the request headers keeps every page dynamically rendered, so
  // Next stamps the per-request CSP nonce (middleware.ts) on its own scripts.
  await headers();

  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
