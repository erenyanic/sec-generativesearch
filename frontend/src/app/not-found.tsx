// The not-found page.
//
// Next's built-in not-found markup is styled with inline `style` attributes
// and a `<style>` element, which the CSP's `style-src 'self' 'nonce-…'`
// refuses, so it rendered unstyled. This page uses Tailwind classes only
// (compiled into the self-hosted stylesheet); never answer it with
// `'unsafe-inline'`. It renders no part of the requested path.

import Link from "next/link";
import type { JSX } from "react";

export default function NotFound(): JSX.Element {
  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col items-center justify-center gap-4 p-6 text-center">
      <h1 className="text-xl font-semibold tracking-tight">Page not found</h1>
      <p className="text-sm text-slate-600">
        The page you asked for does not exist.
      </p>
      <Link
        href="/"
        className="rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700"
      >
        Go to the start page
      </Link>
    </main>
  );
}
