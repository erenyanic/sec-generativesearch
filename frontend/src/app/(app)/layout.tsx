// Layout for every authenticated page. The route group `(app)` does not
// affect URLs — `/dashboard`, `/filings`, `/ingest` remain at the root —
// but co-locates the two gates + shell once.
//
// Auth tiers (outer → inner):
//   - `WelcomeGate` — operator tier. Validates `API_KEY` / `API_ADMIN_KEY`
//     against the backend and mints an HttpOnly admin-session cookie
//     (server-side store; the keys never reach the browser).
//   - `LoginGate` — user tier. Asks for a person's username + password,
//     which every request of the pages below needs (rule A). The password
//     derives a KEK client-side and unlocks the per-user encrypted vault.
//   - `AppShell` — nav bar + sign-out around the page content.

import type { JSX, ReactNode } from "react";

import { AppShell } from "@/components/app-shell";
import { LoginGate } from "@/components/login-gate";
import { AdminNavLink } from "@/components/nav-link";
import { WelcomeGate } from "@/components/welcome-gate";

export default function AuthenticatedLayout({
  children,
}: {
  children: ReactNode;
}): JSX.Element {
  return (
    <WelcomeGate>
      <LoginGate>
        <AppShell adminLink={<AdminNavLink />}>{children}</AppShell>
      </LoginGate>
    </WelcomeGate>
  );
}
