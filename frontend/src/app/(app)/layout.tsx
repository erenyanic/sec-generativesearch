// Layout for every authenticated page. The route group `(app)` does not
// affect URLs — `/dashboard`, `/filings`, `/ingest` remain at the root —
// but co-locates the gate + shell once.
//
// Outer → inner:
//   - `LoginGate` — asks for a person's username + password,
//     which every request of the pages below needs (rule A). The password
//     derives a KEK client-side and unlocks the per-user encrypted vault.
//   - `AppShell` — nav bar + sign-out around the page content.

import type { JSX, ReactNode } from "react";

import { AppShell } from "@/components/app-shell";
import { LoginGate } from "@/components/login-gate";
import { AdminNavLink } from "@/components/nav-link";

export default function AuthenticatedLayout({
  children,
}: {
  children: ReactNode;
}): JSX.Element {
  return (
    <LoginGate>
      <AppShell adminLink={<AdminNavLink />}>{children}</AppShell>
    </LoginGate>
  );
}
